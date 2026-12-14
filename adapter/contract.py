"""Wire types matching park/types.py on the policy branch.

Kept local so the adapter can run without importing the controller package.
JSON uses lists for frozensets (tiers, reserved_action_ids).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


TIERS = frozenset({'gpu', 'cpu', 'ssd'})
ACTION_KINDS = frozenset({'retain', 'demote', 'prefetch', 'release', 'cancel'})
RESULT_STATUSES = frozenset({'accepted', 'completed', 'rejected', 'cancelled'})
ENGINE_EVENT_KINDS = frozenset({'request_started', 'request_finished', 'reset'})

# Qwen2.5-Coder-7B FP16: 2 × 28 layers × 4 KV heads × 128 dim × 2 bytes.
BYTES_PER_TOKEN = 28 * 4 * 128 * 2 * 2  # 57_344 ≈ 56 KiB


@dataclass(frozen=True)
class SessionEvent:
    session_id: str
    context_version: int
    sequence: int
    timestamp: float
    kind: str
    stream_id: str = 'activity'
    request_id: str | None = None

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        if payload['request_id'] is None:
            del payload['request_id']
        return payload


@dataclass(frozen=True)
class CacheEntry:
    session_id: str
    context_version: int
    cache_key: str
    tokens: int
    size_bytes: int
    tiers: frozenset[str]
    evictable: bool = True
    last_used_at: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            'session_id': self.session_id,
            'context_version': self.context_version,
            'cache_key': self.cache_key,
            'tokens': self.tokens,
            'size_bytes': self.size_bytes,
            'tiers': sorted(self.tiers),
            'evictable': self.evictable,
            'last_used_at': self.last_used_at,
        }


@dataclass(frozen=True)
class EngineSnapshot:
    revision: int
    gpu_free_bytes: int
    cpu_free_bytes: int
    ssd_free_bytes: int
    caches: tuple[CacheEntry, ...] = ()
    reserved_action_ids: frozenset[str] = frozenset()
    calibration_id: str = 'unconfigured'
    gpu_capacity_bytes: int | None = None
    cpu_capacity_bytes: int | None = None
    ssd_capacity_bytes: int | None = None

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            'revision': self.revision,
            'gpu_free_bytes': self.gpu_free_bytes,
            'cpu_free_bytes': self.cpu_free_bytes,
            'ssd_free_bytes': self.ssd_free_bytes,
            'caches': [c.to_json() for c in self.caches],
            'reserved_action_ids': sorted(self.reserved_action_ids),
            'calibration_id': self.calibration_id,
        }
        for tier in TIERS:
            capacity = getattr(self, f'{tier}_capacity_bytes')
            if capacity is not None:
                payload[f'{tier}_capacity_bytes'] = capacity
        return payload


@dataclass(frozen=True)
class Action:
    action_id: str
    kind: str
    session_id: str
    context_version: int
    cache_key: str
    source: str | None
    target: str | None
    size_bytes: int
    tokens: int
    reason: str
    issued_at: float
    lease_until: float | None = None
    cancels_action_id: str | None = None

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> Action:
        return cls(
            action_id=payload['action_id'],
            kind=payload['kind'],
            session_id=payload['session_id'],
            context_version=int(payload['context_version']),
            cache_key=payload['cache_key'],
            source=payload.get('source'),
            target=payload.get('target'),
            size_bytes=int(payload['size_bytes']),
            tokens=int(payload['tokens']),
            reason=payload.get('reason', ''),
            issued_at=float(payload['issued_at']),
            lease_until=payload.get('lease_until'),
            cancels_action_id=payload.get('cancels_action_id'),
        )


@dataclass(frozen=True)
class ActionResult:
    action_id: str
    status: str
    reason: str = ''

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SessionPromptState:
    """Last known prompt for a session, used to issue warming / lease requests."""
    prompt_token_ids: list[int] = field(default_factory=list)
    context_version: int = 0
    model: str | None = None
