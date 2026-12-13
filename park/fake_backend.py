"""Deterministic whole-prefix backend for contract tests/examples, not inference.

This backend deliberately counts logical replicas, not shared physical vLLM blocks.
Accept and finish are separate calls so tests control asynchronous races.
"""
from dataclasses import replace

from .types import ActionResult, EngineSnapshot


class ManualClock:
    def __init__(self, now=0.):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        if seconds < 0:
            raise ValueError('Cannot move clock backwards.')
        self.now += seconds


class FakeBackend:
    def __init__(self, *, gpu_bytes, cpu_bytes, ssd_bytes=0, caches=(), calibration_id='unconfigured'):
        self.budgets = dict(gpu=gpu_bytes, cpu=cpu_bytes, ssd=ssd_bytes)
        self.caches = {(c.session_id, c.context_version): c for c in caches}
        self.revision = 0
        self.calibration_id = calibration_id
        self._actions = {}
        self._reservations = {}
        self.snapshot()  # Validate initial budgets.

    def snapshot(self):
        free = self.budgets.copy()
        for c in self.caches.values():
            for tier in c.tiers:
                free[tier] -= c.size_bytes
        for tier, size in self._reservations.values():
            free[tier] -= size
        if any(n < 0 for n in free.values()):
            raise ValueError('Fake backend capacity exceeded.')
        return EngineSnapshot(self.revision, free['gpu'], free['cpu'], free['ssd'],
                              tuple(self.caches.values()), frozenset(self._reservations), self.calibration_id,
                              **{tier + '_capacity_bytes': size for tier, size in self.budgets.items()})

    def accept(self, action):
        if action.action_id in self._actions:
            return ActionResult(action.action_id, 'accepted'), self.snapshot()
        key = (action.session_id, action.context_version)
        c = self.caches.get(key)
        error = None
        if action.kind != 'cancel':
            if c is None or c.cache_key != action.cache_key:
                error = 'prefix_not_present'
            elif action.kind in ('demote', 'release') and not c.evictable:
                error = 'engine_reference_protected'
            elif action.source is not None and action.source not in c.tiers:
                error = 'source_not_present'
        if error is None and action.target and action.target not in c.tiers:
            if getattr(self.snapshot(), action.target + '_free_bytes') < action.size_bytes:
                error = 'engine_capacity_changed'
        if error:
            return ActionResult(action.action_id, 'rejected', error), self.snapshot()
        self._actions[action.action_id] = action
        if action.target and action.target not in c.tiers:
            self._reservations[action.action_id] = (action.target, action.size_bytes)
        self.revision += 1
        return ActionResult(action.action_id, 'accepted'), self.snapshot()

    def finish(self, action_id):
        action = self._actions.pop(action_id)
        self._reservations.pop(action_id, None)
        if action.kind == 'cancel':
            self._actions.pop(action.cancels_action_id, None)
            self._reservations.pop(action.cancels_action_id, None)
        else:
            key = (action.session_id, action.context_version)
            c = self.caches.get(key)
            if c is None or c.cache_key != action.cache_key:
                self.revision += 1
                return ActionResult(action_id, 'rejected', 'prefix_changed'), self.snapshot()
            if action.kind in ('demote', 'release') and not c.evictable:
                self.revision += 1
                return ActionResult(action_id, 'rejected', 'became_reference_protected'), self.snapshot()
            if action.source is not None and action.source not in c.tiers:
                self.revision += 1
                return ActionResult(action_id, 'rejected', 'source_disappeared'), self.snapshot()
            if action.kind == 'release':
                tiers = c.tiers - {action.source} if action.source else frozenset()
                if tiers:
                    self.caches[key] = replace(c, tiers=frozenset(tiers))
                else:
                    del self.caches[key]
            elif action.kind in ('demote', 'prefetch'):
                tiers = c.tiers | {action.target}
                if action.kind == 'demote':
                    tiers = tiers - {action.source}
                self.caches[key] = replace(c, tiers=frozenset(tiers))
        self.revision += 1
        return ActionResult(action_id, 'completed'), self.snapshot()
