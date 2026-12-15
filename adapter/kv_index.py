"""Index of vLLM KV events → per-session block chains and tier residency.

Targets new vLLM (session_id on BlockStored, medium GPU/CPU/STORAGE, ZMQ publisher).
"""
from __future__ import annotations

from collections import Counter, defaultdict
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
    """Ordered prefix chain for one session (context version tracked by adapter)."""
    block_hashes: list[str] = field(default_factory=list)
    tokens: int = 0
    last_used_at: float = 0.0
    context_version: int = 0


class KvEventIndex:
    """Observed cache blocks plus session→hash chains.

    A tier is reported resident only when every full block of the session extent
    is present on that medium (complete replicas only).
    """

    def __init__(self, bytes_per_token: int = BYTES_PER_TOKEN):
        self.bytes_per_token = bytes_per_token
        # Hash and placement identify an observed cache extent. A reuse event
        # reannounces that extent, so it must not increment its occupancy.
        self._blocks: dict[str, dict[tuple, int]] = {}
        self._sessions: dict[str, SessionBlocks] = {}
        # A hash identifies a cumulative token prefix. Different reuse events
        # can describe that hash with different spans, parents, or batch sizes.
        self._prefixes: dict[str, tuple[str | None, int]] = {}
        self._prefix_children: Counter[str] = Counter()
        self._sessions_by_hash: dict[str, set[str]] = defaultdict(set)

    @staticmethod
    def _placement(event: Any) -> tuple:
        return (
            getattr(event, 'medium', None) or MEDIUM_GPU,
            getattr(event, 'group_idx', None),
            getattr(event, 'ownership', None),
        )

    def apply_batch(self, events: Iterable[Any], *, ts: float | None = None) -> bool:
        """Apply BlockStored / BlockRemoved / AllBlocksCleared-like objects.

        Accepts either msgspec structs from vllm.distributed.kv_events or plain
        objects with the same attribute names. Returns True if anything changed.
        """
        changed = False
        removed = set()
        prune = set()
        for event in events:
            if getattr(event, 'locality', None) == 'REMOTE':
                continue
            name = getattr(event, 'type', None) or getattr(event, '__struct_tag__', None) or type(event).__name__
            if name in ('BlockStored', 'BlockStoredEvent'):
                changed |= self._store(event, ts=ts, prune=prune)
            elif name in ('BlockRemoved', 'BlockRemovedEvent'):
                changed |= self._remove(event, removed)
            elif name == 'AllBlocksCleared':
                # vLLM emits this event when resetting the GPU prefix cache.
                for block_hash, placements in list(self._blocks.items()):
                    for placement in list(placements):
                        if placement[0] == MEDIUM_GPU:
                            del placements[placement]
                            changed = True
                    if not placements:
                        del self._blocks[block_hash]
                        removed.add(block_hash)
        # A removal and its reannouncement may share a batch. Decide liveness
        # after applying both, using only sessions affected by final removals.
        affected = {sid for key in removed if key not in self._blocks
                    for sid in self._sessions_by_hash.get(key, ())}
        for sid in affected:
            state = self._sessions[sid]
            if not any(key in self._blocks for key in state.block_hashes):
                del self._sessions[sid]
                self._unlink_session(sid, state.block_hashes)
                prune.update(state.block_hashes)
        self._prune_prefixes(prune | removed)
        return changed

    def _store(self, event: Any, *, ts: float | None, prune: set[str]) -> bool:
        placement = self._placement(event)
        hashes = [_hash_key(h) for h in event.block_hashes]
        if not hashes:
            return False
        block_size = int(event.block_size)
        changed = False
        for block_hash in hashes:
            placements = self._blocks.setdefault(block_hash, {})
            changed |= placements.get(placement) != block_size
            placements[placement] = block_size

        if block_size <= 0:
            return changed

        parent = getattr(event, 'parent_block_hash', None)
        parent_key = _hash_key(parent) if parent is not None else None
        offset = 0 if parent_key is None else self._prefixes.get(parent_key, (None, None))[1]
        for block_hash in hashes:
            previous = self._prefixes.get(block_hash)
            if previous is not None:
                previous_parent, extent = previous
                # Prefer a coarser link at the same extent. Partial entries
                # can be aliases of a larger block and can disappear separately.
                if offset is not None and offset + block_size == extent and parent_key != previous_parent:
                    previous_offset = self._prefixes[previous_parent][1] if previous_parent is not None else 0
                    if offset < previous_offset:
                        self._prefixes[block_hash] = (parent_key, extent)
                        if previous_parent is not None:
                            self._unlink_parent(previous_parent)
                            prune.add(previous_parent)
                        if parent_key is not None:
                            self._prefix_children[parent_key] += 1
                offset = extent
            elif offset is not None:
                offset += block_size
                self._prefixes[block_hash] = (parent_key, offset)
                if parent_key is not None:
                    self._prefix_children[parent_key] += 1
            parent_key = block_hash

        session_id = getattr(event, 'session_id', None)
        tip = hashes[-1]
        if not session_id or tip not in self._prefixes:
            return changed
        state = self._sessions.setdefault(session_id, SessionBlocks())
        if not state.block_hashes or tip not in state.block_hashes or tip == state.block_hashes[-1]:
            chain = []
            key = tip
            while key is not None:
                chain.append(key)
                key = self._prefixes[key][0]
            old = set(state.block_hashes)
            new = set(chain)
            detached = old - new
            self._unlink_session(session_id, detached)
            prune.update(detached)
            for key in new - old:
                self._sessions_by_hash[key].add(session_id)
            state.block_hashes = list(reversed(chain))
            state.tokens = self._prefixes[tip][1]
        if ts is not None:
            state.last_used_at = max(state.last_used_at, ts)
        return True

    def _remove(self, event: Any, removed: set[str]) -> bool:
        placement = self._placement(event)
        changed = False
        for raw_hash in event.block_hashes:
            block_hash = _hash_key(raw_hash)
            placements = self._blocks.get(block_hash)
            if placements is None or placement not in placements:
                continue
            del placements[placement]
            changed = True
            if not placements:
                del self._blocks[block_hash]
                removed.add(block_hash)
        return changed

    def _unlink_session(self, session_id: str, hashes: Iterable[str]) -> None:
        for key in hashes:
            sessions = self._sessions_by_hash[key]
            sessions.remove(session_id)
            if not sessions:
                del self._sessions_by_hash[key]

    def _unlink_parent(self, parent: str) -> None:
        self._prefix_children[parent] -= 1
        if not self._prefix_children[parent]:
            del self._prefix_children[parent]

    def _prune_prefixes(self, candidates: Iterable[str]) -> None:
        pending = list(candidates)
        while pending:
            key = pending.pop()
            if key in self._blocks or key in self._sessions_by_hash or key in self._prefix_children:
                continue
            parent, _ = self._prefixes.pop(key, (None, 0))
            if parent is not None:
                self._unlink_parent(parent)
                pending.append(parent)

    def media_for(self, block_hash: str) -> set[str]:
        return {placement[0] for placement in self._blocks.get(block_hash, ())}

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
        evictable: bool = True,
        now: float | None = None,
    ) -> CacheEntry | None:
        state = self._sessions.get(session_id)
        if state is None or not state.block_hashes:
            return None
        tiers = self.session_physical_tiers(session_id)
        if not tiers:
            return None
        tokens = state.tokens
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

    def exclusive_hashes(self, session_id: str) -> list[str] | None:
        state = self._sessions.get(session_id)
        if state is None:
            return None
        keys = set(state.block_hashes)
        if any(keys.intersection(other.block_hashes) for sid, other in self._sessions.items() if sid != session_id):
            return None
        return list(state.block_hashes)

    def drop_session(self, session_id: str) -> None:
        state = self._sessions.pop(session_id, None)
        if state is not None:
            self._unlink_session(session_id, state.block_hashes)
            self._prune_prefixes(state.block_hashes)

    def known_sessions(self) -> list[str]:
        return sorted(self._sessions)

    def resident_bytes(self) -> dict[str, int]:
        used = dict.fromkeys(MEDIUM_TO_TIER.values(), 0)
        for placements in self._blocks.values():
            for placement, block_size in placements.items():
                tier = MEDIUM_TO_TIER.get(placement[0])
                if tier is not None:
                    used[tier] += block_size * self.bytes_per_token
        return used
