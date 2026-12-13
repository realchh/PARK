"""Version-1 contracts for the emitter, controller, and engine adapter."""
from dataclasses import dataclass
import math


TIERS = frozenset({'gpu', 'cpu', 'ssd'})
SIGNALS = frozenset({'typing', 'idle', 'away', 'awaiting', 'agent_tool',
                     'request_started', 'request_finished', 'closed', 'reset'})


def natural(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer.')


def timestamp(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError('Timestamps must be finite nonnegative seconds.')


def identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Identifiers must be nonempty strings.')


@dataclass(frozen=True)
class SessionEvent:
    session_id: str
    context_version: int
    sequence: int
    timestamp: float
    kind: str
    stream_id: str = 'activity'
    request_id: str | None = None

    def __post_init__(self):
        identifier(self.session_id)
        identifier(self.stream_id)
        if self.kind not in SIGNALS:
            raise ValueError('Event requires session/stream IDs and a supported kind.')
        natural(self.context_version, 'context_version')
        natural(self.sequence, 'sequence')
        timestamp(self.timestamp)
        if self.kind in ('request_started', 'request_finished') and not self.request_id:
            raise ValueError('Request lifecycle events require a request_id.')
        if self.request_id is not None:
            identifier(self.request_id)


@dataclass(frozen=True)
class CacheEntry:
    session_id: str
    context_version: int
    cache_key: str
    tokens: int
    size_bytes: int
    tiers: frozenset[str]
    evictable: bool = True
    last_used_at: float = 0.

    def __post_init__(self):
        identifier(self.session_id)
        identifier(self.cache_key)
        natural(self.context_version, 'context_version')
        natural(self.tokens, 'tokens')
        natural(self.size_bytes, 'size_bytes')
        object.__setattr__(self, 'tiers', frozenset(self.tiers))
        if not self.tokens or not self.size_bytes or not self.tiers or not self.tiers <= TIERS:
            raise ValueError('Cache requires positive tokens/bytes and valid residency tiers.')
        if type(self.evictable) is not bool:
            raise ValueError('evictable must be a boolean.')
        timestamp(self.last_used_at)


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

    def __post_init__(self):
        for name in ['revision', 'gpu_free_bytes', 'cpu_free_bytes', 'ssd_free_bytes']:
            natural(getattr(self, name), name)
        identifier(self.calibration_id)
        for tier in TIERS:
            capacity = getattr(self, tier + '_capacity_bytes')
            if capacity is not None:
                natural(capacity, tier + '_capacity_bytes')
                if getattr(self, tier + '_free_bytes') > capacity:
                    raise ValueError('Free capacity exceeds total tier capacity.')
        object.__setattr__(self, 'caches', tuple(self.caches))
        object.__setattr__(self, 'reserved_action_ids', frozenset(self.reserved_action_ids))
        if any(not isinstance(c, CacheEntry) for c in self.caches):
            raise ValueError('Snapshot caches must be CacheEntry values.')
        for action_id in self.reserved_action_ids:
            identifier(action_id)
        keys = [(c.session_id, c.context_version) for c in self.caches]
        if len(keys) != len(set(keys)):
            raise ValueError('Snapshot supports one whole-prefix entry per session/context.')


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


@dataclass(frozen=True)
class ActionResult:
    action_id: str
    status: str  # accepted, completed, rejected, cancelled
    reason: str = ''

    def __post_init__(self):
        identifier(self.action_id)
        if not self.action_id or self.status not in {'accepted', 'completed', 'rejected', 'cancelled'}:
            raise ValueError('Invalid action result.')
