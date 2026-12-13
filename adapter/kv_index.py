"""Index of vLLM KV events → per-session block chains and tier residency.

Targets new vLLM (session_id on BlockStored, medium GPU/CPU/STORAGE, ZMQ publisher).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

from .contract import BYTES_PER_TOKEN, CacheEntry

# Medium strings published by vLLM KV events.
MEDIUM_GPU = 'GPU'
MEDIUM_CPU = 'CPU'
MEDIUM_STORAGE = 'STORAGE'

MEDIUM_TO_TIER = {
    MEDIUM_GPU: 'gpu',
    MEDIUM_CPU: 'cpu',
    MEDIUM_STORAGE: 'ssd',
}


def _hash_key(value: Any) -> str:
    if isinstance(value, (bytes, bytearray)):
        return value.hex()
    return str(value)


@dataclass
class SessionBlocks:
    """Ordered full-block chain for one session (context version tracked by adapter)."""
    block_hashes: list[str] = field(default_factory=list)
    tokens: int = 0
    block_size: int = 16
    last_used_at: float = 0.0
    context_version: int = 0


class KvEventIndex:
    """Reference-counted block→medium map plus session→hash chains.

    A tier is reported resident only when every full block of the session extent
    is present on that medium (complete replicas only).
    """

    def __init__(self, bytes_per_token: int = BYTES_PER_TOKEN):
        self.bytes_per_token = bytes_per_token
        # block_hash -> medium -> refcount
        self._media: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._sessions: dict[str, SessionBlocks] = {}
        # hash -> sessions that currently include it in their chain
        self._hash_sessions: dict[str, set[str]] = defaultdict(set)

    def clear(self) -> None:
        self._media.clear()
        self._sessions.clear()
        self._hash_sessions.clear()

    def apply_batch(self, events: Iterable[Any], *, ts: float | None = None) -> bool:
        """Apply BlockStored / BlockRemoved / AllBlocksCleared-like objects.

        Accepts either msgspec structs from vllm.distributed.kv_events or plain
        objects with the same attribute names. Returns True if anything changed.
        """
        changed = False
        for event in events:
            name = type(event).__name__
            tag = getattr(event, 'type', None) or name
            if tag in ('BlockStored', 'BlockStoredEvent') or name == 'BlockStored':
                changed |= self._store(event, ts=ts)
            elif tag in ('BlockRemoved', 'BlockRemovedEvent') or name == 'BlockRemoved':
                changed |= self._remove(event)
            elif tag in ('AllBlocksCleared',) or name == 'AllBlocksCleared':
                if self._media or self._sessions:
                    self.clear()
                    changed = True
            else:
                # Tagged msgspec may expose __struct_tag__
                struct_tag = getattr(event, '__struct_tag__', None)
                if struct_tag == 'BlockStored':
                    changed |= self._store(event, ts=ts)
                elif struct_tag == 'BlockRemoved':
                    changed |= self._remove(event)
                elif struct_tag == 'AllBlocksCleared':
                    if self._media or self._sessions:
                        self.clear()
                        changed = True
        return changed

    def _store(self, event: Any, *, ts: float | None) -> bool:
        medium = getattr(event, 'medium', None) or MEDIUM_GPU
        hashes = [_hash_key(h) for h in (getattr(event, 'block_hashes', None) or ())]
        if not hashes:
            return False
        changed = False
        for h in hashes:
            before = self._media[h][medium]
            self._media[h][medium] = before + 1
            if before == 0:
                changed = True

        session_id = getattr(event, 'session_id', None)
        if not session_id:
            return changed

        block_size = int(getattr(event, 'block_size', 16) or 16)
        token_ids = list(getattr(event, 'token_ids', None) or ())
        parent = getattr(event, 'parent_block_hash', None)
        parent_key = _hash_key(parent) if parent is not None else None

        state = self._sessions.get(session_id)
        if state is None:
            state = SessionBlocks(block_size=block_size)
            self._sessions[session_id] = state

        # Extend or rebuild the chain from parent linkage.
        if not state.block_hashes:
            state.block_hashes = list(hashes)
        elif parent_key is not None and state.block_hashes and state.block_hashes[-1] == parent_key:
            state.block_hashes.extend(hashes)
        elif hashes[0] in state.block_hashes:
            # Re-announcement of an existing prefix; keep longest chain.
            pass
        else:
            # New chain (context change or first observation for this session).
            for old in state.block_hashes:
                self._hash_sessions[old].discard(session_id)
            state.block_hashes = list(hashes)

        for h in state.block_hashes:
            self._hash_sessions[h].add(session_id)

        # Full blocks only: tokens rounded down to a block multiple.
        if token_ids:
            added = len(token_ids)
            # Prefer explicit token count from the event payload length when
            # extending; otherwise derive from chain length.
            state.tokens = max(state.tokens, len(state.block_hashes) * block_size)
            # If the event carries exactly one block's tokens, grow by that.
            if added and added <= block_size:
                state.tokens = max(state.tokens, (len(state.block_hashes) - 1) * block_size + added)
                # Still report only full blocks in entries (see session_entry).
            else:
                state.tokens = max(state.tokens, added if added % block_size == 0 else (added // block_size) * block_size)
        else:
            state.tokens = max(state.tokens, len(state.block_hashes) * block_size)

        state.block_size = block_size
        if ts is not None:
            state.last_used_at = max(state.last_used_at, float(ts))
        return True

    def _remove(self, event: Any) -> bool:
        medium = getattr(event, 'medium', None) or MEDIUM_GPU
        hashes = [_hash_key(h) for h in (getattr(event, 'block_hashes', None) or ())]
        changed = False
        for h in hashes:
            counts = self._media.get(h)
            if not counts or medium not in counts:
                continue
            counts[medium] -= 1
            if counts[medium] <= 0:
                del counts[medium]
                changed = True
            if not counts:
                del self._media[h]
        return changed

    def media_for(self, block_hash: str) -> set[str]:
        return {m for m, n in self._media.get(block_hash, {}).items() if n > 0}

    def session_physical_tiers(self, session_id: str) -> frozenset[str]:
        state = self._sessions.get(session_id)
        if state is None or not state.block_hashes:
            return frozenset()
        full_hashes = state.block_hashes
        present = {MEDIUM_GPU, MEDIUM_CPU, MEDIUM_STORAGE}
        for h in full_hashes:
            present &= self.media_for(h)
            if not present:
                break
        return frozenset(MEDIUM_TO_TIER[m] for m in present if m in MEDIUM_TO_TIER)

    def session_entry(
        self,
        session_id: str,
        *,
        claimed_tiers: frozenset[str] | None = None,
        evictable: bool = True,
        now: float | None = None,
    ) -> CacheEntry | None:
        state = self._sessions.get(session_id)
        if state is None or not state.block_hashes:
            return None
        physical = self.session_physical_tiers(session_id)
        tiers = physical if claimed_tiers is None else (physical & claimed_tiers)
        if not tiers:
            return None
        # Full blocks only.
        block_size = state.block_size or 16
        tokens = (len(state.block_hashes)) * block_size
        if tokens <= 0:
            return None
        cache_key = state.block_hashes[-1]
        last_used = state.last_used_at
        if now is not None:
            last_used = min(last_used, now) if last_used else now
        return CacheEntry(
            session_id=session_id,
            context_version=state.context_version,
            cache_key=cache_key,
            tokens=tokens,
            size_bytes=tokens * self.bytes_per_token,
            tiers=tiers,
            evictable=evictable,
            last_used_at=last_used,
        )

    def set_context_version(self, session_id: str, context_version: int) -> None:
        state = self._sessions.get(session_id)
        if state is not None:
            state.context_version = context_version

    def drop_session(self, session_id: str) -> None:
        state = self._sessions.pop(session_id, None)
        if state is None:
            return
        for h in state.block_hashes:
            self._hash_sessions[h].discard(session_id)

    def known_sessions(self) -> list[str]:
        return sorted(self._sessions)

    def gpu_resident_blocks(self) -> int:
        return sum(1 for counts in self._media.values() if counts.get(MEDIUM_GPU, 0) > 0)

    def cpu_resident_blocks(self) -> int:
        return sum(1 for counts in self._media.values() if counts.get(MEDIUM_CPU, 0) > 0)

    def ssd_resident_blocks(self) -> int:
        return sum(1 for counts in self._media.values() if counts.get(MEDIUM_STORAGE, 0) > 0)

    def covers_extent(self, session_id: str, medium: str) -> bool:
        state = self._sessions.get(session_id)
        if state is None or not state.block_hashes:
            return False
        return all(medium in self.media_for(h) for h in state.block_hashes)
