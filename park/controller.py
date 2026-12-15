"""Single-threaded controller: decisions are proposals, never tensor operations.

Callers serialize events, snapshots, ticks, and results on one control loop.
An engine adapter owns physical blocks, validates every proposal, and reports
authoritative snapshots. There are no network, torch, or vLLM dependencies.
"""
from collections import Counter
from dataclasses import dataclass
import math
import time
import uuid

from .policy import HeuristicConfig, ParkHeuristic
from .types import Action, ActionResult, CacheEntry, EngineSnapshot, SessionEvent, TIERS, identifier, natural


@dataclass
class _Session:
    context_version: int
    activity: str = 'idle'
    lifecycle: str = 'idle'
    activity_at: float = -1.
    last_typing_at: float = -1.
    lifecycle_at: float = -1.
    policy_state: str = 'idle'
    signal_at: float = 0.
    has_signal: bool = False
    active: bool = False
    closed: bool = False
    next_check: float | None = None


class Controller:
    def __init__(self, costs, config=None, clock=time.monotonic, *,
                 controller_id=None, calibration_id='unconfigured', action_timeout_s=60.,
                 supported_actions=None, gpu_demotion_requires_backing=False):
        controller_id = controller_id or uuid.uuid4().hex
        identifier(controller_id)
        identifier(calibration_id)
        if not math.isfinite(action_timeout_s) or action_timeout_s <= 0:
            raise ValueError('Controller ID and positive finite action timeout are required.')
        self.costs = costs  # get('cpu'|'disk', tokens) -> synchronized restoration milliseconds
        self.heuristic = ParkHeuristic(config or HeuristicConfig())
        self.clock = clock
        self.controller_id = controller_id
        self.calibration_id = calibration_id
        self._cost_cache = {}
        self.action_timeout_s = action_timeout_s
        self._supported_actions = None if supported_actions is None else frozenset(supported_actions)
        self._gpu_demotion_requires_backing = gpu_demotion_requires_backing
        self.snapshot = None
        self._sessions = {}
        self._sequences = {}
        self._active_requests = {}
        self._pending = {}
        self._accepted = set()
        self._cancelling = set()
        self._blocked = set()
        self._intents = set()
        self._pressure = {}
        self._counter = 0
        self._now = -math.inf
        self.stats = Counter()

    def _time(self):
        now = self.clock()
        if not math.isfinite(now) or now < 0 or now < self._now:
            raise ValueError('Controller clock must be finite, nonnegative, and monotonic.')
        self._now = now
        return now

    @property
    def pending_actions(self):
        return tuple(self._pending.values())

    @property
    def unaccepted_actions(self):
        """At-least-once delivery view; the adapter must deduplicate action IDs."""
        return tuple(a for a in self._pending.values()
                     if a.action_id not in self._accepted and a.action_id not in self._cancelling)

    def session_state(self, session_id):
        """Return a copy for diagnostics; no mutable internal state escapes."""
        state = self._sessions.get(session_id)
        if state is None:
            return None
        return {**vars(state), 'active_request_ids': tuple(sorted(
            self._active_requests.get((session_id, state.context_version), ())))}

    def next_deadline(self):
        deadlines = [s.next_check for s in self._sessions.values() if s.next_check is not None]
        deadlines += [a.issued_at + self.action_timeout_s for a in self._pending.values()
                      if a.kind in ('prefetch', 'demote', 'release') and a.action_id not in self._cancelling]
        return min((t for t in deadlines if t > self._now), default=None)

    def _install(self, snapshot):
        if not isinstance(snapshot, EngineSnapshot):
            raise TypeError('Expected EngineSnapshot.')
        if snapshot.calibration_id != self.calibration_id:
            raise ValueError('Engine/calibration identity mismatch; do not mix native/YaRN or model layouts.')
        if self.snapshot is not None:
            if snapshot.revision < self.snapshot.revision:
                self.stats['stale_snapshots'] += 1
                return False
            if snapshot.revision == self.snapshot.revision and snapshot != self.snapshot:
                raise ValueError('Different engine snapshots must have different revisions.')
        for c in snapshot.caches:
            if c.last_used_at > self._now:
                raise ValueError('Cache last-used timestamp is ahead of controller clock.')
            if self.snapshot:
                old = self._entry_identity(self.snapshot, c.session_id, c.context_version, c.cache_key)
                if old and (old.tokens, old.size_bytes) != (c.tokens, c.size_bytes):
                    raise ValueError('An immutable cache_key cannot change token extent or byte layout.')
            # Preflight every necessary curve before issuing any actions for this snapshot.
            self._restore_ms('cpu', c.tokens)
            if 'ssd' in c.tiers or snapshot.ssd_free_bytes:
                self._restore_ms('disk', c.tokens)
        if self.snapshot is None or snapshot.revision != self.snapshot.revision:
            self._blocked.clear()
        self.snapshot = snapshot
        for c in snapshot.caches:
            # Start idle decay at observation time. Only events establish signal order.
            s = self._sessions.setdefault(c.session_id, _Session(c.context_version, signal_at=self._now))
            if c.context_version == s.context_version and 'gpu' in c.tiers and s.next_check is None:
                s.next_check = self._now + self.heuristic.config.idle_s
        return True

    def _restore_ms(self, tier, tokens):
        key = (tier, tokens)
        if key not in self._cost_cache:
            value = self.costs.get(tier, tokens)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError('Restoration costs must be finite nonnegative milliseconds.')
            self._cost_cache[key] = value
        return self._cost_cache[key]

    def observe(self, snapshot):
        self._time()
        if not self._install(snapshot):
            return []
        return self._drive()

    def handle(self, event):
        self._time()
        if not isinstance(event, SessionEvent):
            raise TypeError('Expected SessionEvent; oracle/future fields are not part of the contract.')
        if event.timestamp > self._now:
            raise ValueError('Future events are not available to the policy.')
        s = self._sessions.get(event.session_id)
        new_session = s is None
        if new_session:
            s = self._sessions[event.session_id] = _Session(event.context_version, signal_at=event.timestamp)
        if event.context_version < s.context_version:
            # Finish old requests without changing the newer context's lifecycle.
            key = (event.session_id, event.context_version)
            active = self._active_requests.get(key, set())
            if event.kind == 'request_finished' and event.request_id in active:
                previous = self._sequences.get((event.session_id, event.context_version, event.stream_id))
                if (event.timestamp < active[event.request_id] or
                        (previous and (event.sequence <= previous[0] or event.timestamp < previous[1]))):
                    self.stats['stale_events'] += 1
                    return []
                del active[event.request_id]
                self._sequences[event.session_id, event.context_version, event.stream_id] = (event.sequence, event.timestamp)
                self.stats['old_context_requests_finished'] += 1
                return self._drive()
            self.stats['stale_events'] += 1
            return []
        if event.context_version > s.context_version and event.kind != 'reset':
            self.stats['unknown_context_events'] += 1
            return []
        key = (event.session_id, event.context_version, event.stream_id)
        previous = self._sequences.get(key)
        if previous and (event.sequence <= previous[0] or event.timestamp < previous[1]):
            self.stats['stale_events'] += 1
            return []
        if event.kind == 'reset' and not new_session and event.context_version <= s.context_version:
            self.stats['stale_events'] += 1
            return []
        active = self._active_requests.get((event.session_id, event.context_version), {})
        if event.kind == 'request_started' and event.request_id in active:
            self.stats['duplicate_request_events'] += 1
            return []
        if event.kind == 'request_finished' and event.request_id not in active:
            self.stats['unknown_request_finishes'] += 1
            return []
        if event.kind == 'request_finished' and event.timestamp < active[event.request_id]:
            self.stats['stale_events'] += 1
            return []
        if event.kind == 'closed' and event.timestamp < s.last_typing_at:
            self.stats['stale_events'] += 1
            return []
        self._sequences[key] = (event.sequence, event.timestamp)
        self._blocked.clear()  # A new causal event permits reconsidering a rejected proposal.
        actions = []
        if event.kind == 'reset':
            # Do not change the authoritative old cache or refund in-flight reservations.
            self._sessions[event.session_id] = s = _Session(event.context_version, signal_at=event.timestamp)
            self._intents.discard(event.session_id)
            for a in list(self._pending.values()):
                if a.session_id == event.session_id and a.kind in ('prefetch', 'demote', 'retain'):
                    self._cancel(a, 'context_reset', actions)
        elif event.kind in ('typing', 'idle', 'away'):
            if event.timestamp < s.activity_at:
                self.stats['stale_events'] += 1
                return []
            s.activity, s.activity_at = event.kind, event.timestamp
            if event.kind == 'typing':
                s.last_typing_at = event.timestamp
                if event.timestamp >= s.lifecycle_at:
                    s.closed = False
                self._intents.add(event.session_id)
            else:
                self._intents.discard(event.session_id)
            if event.kind == 'away':
                for a in list(self._pending.values()):
                    if a.session_id == event.session_id and a.kind == 'prefetch':
                        self._cancel(a, 'away_hint', actions)
        else:
            if event.timestamp < s.lifecycle_at and event.kind not in ('request_started', 'request_finished'):
                self.stats['stale_events'] += 1
                return []
            if event.timestamp >= s.lifecycle_at:
                s.lifecycle, s.lifecycle_at = self.heuristic.tool_round(s.lifecycle, event.kind), event.timestamp
            request_key = (event.session_id, event.context_version)
            if event.kind == 'request_started':
                self._active_requests.setdefault(request_key, {})[event.request_id] = event.timestamp
                s.active, s.closed = True, False
                self._intents.discard(event.session_id)
                for a in list(self._pending.values()):
                    if a.session_id == event.session_id and a.kind in ('demote', 'release', 'retain'):
                        self._cancel(a, 'request_arrived', actions)
            elif event.kind == 'request_finished':
                self._active_requests[request_key].pop(event.request_id)
                s.active = bool(self._active_requests[request_key])
                s.next_check = None if s.active else self._now + self.heuristic.config.idle_s
            elif event.kind == 'closed':
                s.closed = True  # Hint only: a later real request can reopen the session.
                self._intents.discard(event.session_id)
                for a in list(self._pending.values()):
                    if a.session_id == event.session_id and a.kind in ('prefetch', 'demote', 'retain'):
                        self._cancel(a, 'close_hint', actions)
        if self.heuristic.config.triage != 'latest' and event.kind != 'reset':
            s.policy_state, s.signal_at = self.heuristic.triage(s.activity, s.activity_at, s.lifecycle,
                                                                s.lifecycle_at, self._now)
            s.has_signal = True
        # Preserve the replay's last-signal heuristic while retaining both state channels.
        elif not s.has_signal or event.timestamp >= s.signal_at:
            s.policy_state = 'idle' if event.kind in ('request_started', 'request_finished', 'reset') else event.kind
            s.signal_at = event.timestamp
            s.has_signal = True
        return actions + self._drive()

    def pressure(self, tier, required_free_bytes, *, exclude_sessions=(), snapshot=None):
        """Ask for free capacity, not allocation. Reissue with zero to clear demand."""
        self._time()
        if snapshot is not None and not self._install(snapshot):
            return []
        if tier not in TIERS:
            raise ValueError('Unknown tier.')
        natural(required_free_bytes, 'required_free_bytes')
        capacity = getattr(self.snapshot, tier + '_capacity_bytes', None)
        if capacity is not None and required_free_bytes > capacity:
            raise ValueError('Required free bytes exceed total tier capacity.')
        if required_free_bytes:
            self._pressure[tier] = (required_free_bytes, frozenset(exclude_sessions))
        else:
            self._pressure.pop(tier, None)
        return self._drive()

    def tick(self):
        self._time()
        return self._drive()

    def _entry(self, action):
        if self.snapshot is None:
            return None
        return self._entry_identity(self.snapshot, action.session_id, action.context_version, action.cache_key)

    @staticmethod
    def _entry_identity(snapshot, session_id, version, cache_key):
        return next((c for c in snapshot.caches if (c.session_id, c.context_version, c.cache_key) ==
                     (session_id, version, cache_key)), None)

    def available_bytes(self, tier):
        if tier not in TIERS or self.snapshot is None:
            return 0
        free = getattr(self.snapshot, tier + '_free_bytes')
        for a in self._pending.values():
            if a.target != tier or a.action_id in self.snapshot.reserved_action_ids:
                continue
            entry = self._entry(a)
            if entry is None or tier not in entry.tiers:
                free -= a.size_bytes
        return max(0, free)

    def _busy(self, c):
        return any((a.session_id, a.context_version, a.cache_key) ==
                   (c.session_id, c.context_version, c.cache_key) for a in self._pending.values())

    def _emit(self, c, kind, source, target, reason, actions, *, cancels=None):
        if self._supported_actions is not None and (kind, source) not in self._supported_actions:
            return None
        signature = (self.snapshot.revision, c.session_id, c.context_version, c.cache_key, kind)
        if signature in self._blocked:
            return None
        self._counter += 1
        a = Action(f'{self.controller_id}:{self._counter}', kind, c.session_id,
                   c.context_version, c.cache_key, source, target, c.size_bytes, c.tokens,
                   reason, self._now, self._now + self.heuristic.config.horizon_s if kind == 'retain' else None,
                   cancels)
        self._pending[a.action_id] = a
        actions.append(a)
        self.stats['issued_' + kind] += 1
        return a

    def _cancel(self, action, reason, actions):
        if action.action_id in self._cancelling:
            return None
        # Identity survives cache invalidation or a snapshot dropping the old entry.
        c = self._entry(action) or CacheEntry(action.session_id, action.context_version,
                 action.cache_key, action.tokens, action.size_bytes, frozenset({action.source or 'gpu'}))
        a = self._emit(c, 'cancel', None, None, reason, actions, cancels=action.action_id)
        if a:
            self._cancelling.add(action.action_id)
        return a

    def _can_demote_to(self, c, target):
        held_bytes, _ = self._pressure.get(target, (0, ()))
        return target in c.tiers or self.available_bytes(target) >= c.size_bytes + held_bytes

    def _demote(self, c, reason, actions):
        s = self._sessions[c.session_id]
        if s.closed or c.context_version < s.context_version:
            return self._emit(c, 'release', None, None, 'closed_or_obsolete_context', actions)
        for target in ('cpu', 'ssd'):
            if target in c.tiers or (not self._gpu_demotion_requires_backing and self._can_demote_to(c, target)):
                return self._emit(c, 'demote', 'gpu', target, reason, actions)
        return self._emit(c, 'release', 'gpu', None, reason + '_no_backing_capacity', actions)

    def _make_room(self, tier, size, excludes, actions, *, prefetch_probability=None):
        capacity = getattr(self.snapshot, tier + '_capacity_bytes')
        if capacity is not None and size > capacity:
            self.stats['oversize_capacity_requests'] += 1
            return False
        if self.available_bytes(tier) >= size:
            return True
        # Serialize reclamation: wait for authoritative freed bytes instead of
        # evicting more victims while a sufficient-looking move is still in flight.
        for action in self._pending.values():
            entry = self._entry(action)
            frees_tier = (action.kind == 'demote' and action.source == tier or
                          action.kind == 'release' and entry is not None and tier in entry.tiers
                          and action.source in (None, tier))
            original = self._pending.get(action.cancels_action_id)
            if frees_tier or (action.kind == 'cancel' and original and original.target == tier):
                self.stats['capacity_waits'] += 1
                return False
        candidates = []
        for c in self.snapshot.caches:
            s = self._sessions[c.session_id]
            if (c.session_id in excludes or self._active_requests.get((c.session_id, c.context_version))
                    or c.context_version > s.context_version or not c.evictable):
                continue
            # Only foreground reclamation can choose an in-flight prefetch as a victim.
            inflight = None
            if prefetch_probability is None:
                inflight = next((a for a in self._pending.values() if a.kind == 'prefetch'
                                 and self._entry(a) == c and a.action_id not in self._cancelling), None)
            if tier not in c.tiers and not (tier == 'gpu' and inflight):
                continue
            if self._busy(c) and inflight is None:
                continue
            probability = self.heuristic.probability(s.policy_state, s.signal_at, self._now) if tier == 'gpu' else 0.
            if prefetch_probability is not None and probability >= prefetch_probability:
                continue
            candidates.append(((probability, c.last_used_at, c.session_id), c, inflight))
        for _, c, inflight in sorted(candidates, key=lambda x: x[0]):
            if inflight:
                proposal = self._cancel(inflight, 'gpu_pressure', actions)
            elif tier == 'gpu':
                proposal = self._demote(c, 'gpu_pressure', actions)
            elif tier == 'cpu' and self._can_demote_to(c, 'ssd'):
                proposal = self._emit(c, 'demote', 'cpu', 'ssd', 'cpu_pressure', actions)
            else:
                proposal = self._emit(c, 'release', tier, None, tier + '_pressure', actions)
            if proposal is not None:
                break
        self.stats['capacity_waits'] += 1
        return False  # Source capacity stays occupied until the engine confirms completion.

    def _drive(self):
        actions = []
        if self.snapshot is None:
            return actions
        for a in list(self._pending.values()):
            if a.kind in ('prefetch', 'demote', 'release'):
                if self._entry(a) is None:
                    self._cancel(a, 'prefix_replaced', actions)
                elif self._now >= a.issued_at + self.action_timeout_s:
                    self._cancel(a, 'action_timeout', actions)
        for tier, (size, excludes) in list(self._pressure.items()):
            self._make_room(tier, size, excludes, actions)
        prefetches = []
        for c in sorted(self.snapshot.caches, key=lambda x: (x.session_id, x.context_version)):
            s = self._sessions[c.session_id]
            if self._active_requests.get((c.session_id, c.context_version)) or not c.evictable or self._busy(c):
                continue
            if c.context_version > s.context_version:
                continue  # Wait for a causal reset; never delete an unannounced newer context.
            if s.closed or c.context_version < s.context_version:
                self._emit(c, 'release', None, None, 'closed_or_obsolete_context', actions)
                continue
            if 'gpu' in c.tiers:
                if s.policy_state == 'away' or (s.next_check is not None and self._now >= s.next_check):
                    cost = self._restore_ms('cpu', c.tokens)
                    if self.heuristic.should_demote(s.policy_state, s.signal_at, self._now, cost, c.size_bytes / 2**20):
                        self._demote(c, 'low_expected_reuse', actions)
                    else:
                        if self._emit(c, 'retain', 'gpu', None, 'expected_reuse', actions):
                            s.next_check = self._now + self.heuristic.config.horizon_s
                continue
            if c.session_id not in self._intents or 'gpu' in self._pressure:
                continue
            source = 'cpu' if 'cpu' in c.tiers else 'ssd'
            cost = self._restore_ms('cpu' if source == 'cpu' else 'disk', c.tokens)
            if not self.heuristic.should_prefetch(s.policy_state, s.signal_at, self._now, cost, c.size_bytes / 2**20):
                self._intents.discard(c.session_id)
                continue
            probability = self.heuristic.probability(s.policy_state, s.signal_at, self._now)
            prefetches.append((probability, c, source))
        # Keep session order on ties.
        for probability, c, source in sorted(prefetches, key=lambda p: p[0], reverse=True):
            if self._make_room('gpu', c.size_bytes, {c.session_id}, actions, prefetch_probability=probability):
                self._emit(c, 'prefetch', source, 'gpu', 'typing_expected_reuse', actions)
        return actions

    def complete(self, result, snapshot=None):
        """Accepted is not completed. Terminal feedback requires an engine snapshot."""
        self._time()
        if not isinstance(result, ActionResult):
            raise TypeError('Expected ActionResult.')
        action = self._pending.get(result.action_id)
        if action is None:
            self.stats['duplicate_or_unknown_results'] += 1
            return []
        if snapshot is not None and self.snapshot is not None and snapshot.revision < self.snapshot.revision:
            self.stats['stale_results'] += 1
            return []
        if result.status == 'accepted':
            if snapshot is not None:
                self._install(snapshot)
            self._accepted.add(action.action_id)
            return []
        if snapshot is None:
            raise ValueError('Terminal feedback requires an authoritative EngineSnapshot.')
        if action.action_id in snapshot.reserved_action_ids:
            raise ValueError('Terminal action still has an engine reservation.')
        # Check identity/state before allowing a completion to refund reservations.
        entry = next((c for c in snapshot.caches if (c.session_id, c.context_version, c.cache_key) ==
                      (action.session_id, action.context_version, action.cache_key)), None)
        if result.status == 'completed':
            if action.kind in ('demote', 'prefetch'):
                if entry is None or action.target not in entry.tiers:
                    raise ValueError('Completed transfer has no valid destination in the snapshot.')
                if action.kind == 'demote' and action.source in entry.tiers:
                    raise ValueError('Completed demotion must release its source claim.')
            if action.kind == 'release' and entry is not None:
                if action.source is None or action.source in entry.tiers:
                    raise ValueError('Completed release must remove the requested cache claim.')
        if action.kind == 'cancel' and result.status in ('completed', 'cancelled'):
            if action.cancels_action_id in snapshot.reserved_action_ids:
                raise ValueError('Cancellation cannot complete while the original reservation remains.')
        self._install(snapshot)
        del self._pending[action.action_id]
        self._accepted.discard(action.action_id)
        if action.kind == 'cancel':
            original = action.cancels_action_id
            self._cancelling.discard(original)
            if result.status in ('completed', 'cancelled'):
                self._pending.pop(original, None)
                self._accepted.discard(original)
        else:
            self._cancelling.discard(action.action_id)
        if result.status in ('rejected', 'cancelled'):
            self._blocked.add((snapshot.revision, action.session_id, action.context_version, action.cache_key, action.kind))
        s = self._sessions.get(action.session_id)
        if s and s.context_version != action.context_version:
            self.stats['obsolete_context_results'] += 1
        self.stats['result_' + result.status] += 1
        self.stats[f'result_{action.kind}_{result.status}'] += 1
        return self._drive()
