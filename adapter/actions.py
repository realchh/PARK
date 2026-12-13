"""Execute controller Actions against new vLLM (OffloadingConnector).

Fidelity notes (see PARK_project_explainer.html §17.4):
- prefetch: warming request; completed when GPU BlockStored covers the extent
- demote GPU→CPU: ensure CPU replica, then drop the adapter's GPU claim (logical)
- demote CPU→SSD: write-through already exists under TieringOffloadingSpec; drop CPU claim
- retain: cpu.retain via KV hints when Route B / enable_kv_hints; else reject
- release: drop claims; cpu.release hint when available
- cancel: abort in-flight warming / reconcile
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from .contract import Action, ActionResult
from .engine import EngineProxy, build_cpu_release_hints, build_cpu_retain_hints
from .kv_index import MEDIUM_CPU, MEDIUM_GPU, MEDIUM_STORAGE, KvEventIndex


NowFn = Callable[[], float]


@dataclass
class PendingAction:
    action: Action
    status: str = 'accepted'
    warming_request_id: str | None = None
    accepted_at: float = 0.0
    note: str = ''


class ActionExecutor:
    def __init__(
        self,
        index: KvEventIndex,
        engine: EngineProxy,
        *,
        clock: NowFn = time.monotonic,
        prefetch_timeout_s: float = 120.0,
    ):
        self.index = index
        self.engine = engine
        self.clock = clock
        self.prefetch_timeout_s = prefetch_timeout_s
        self.claimed_tiers: dict[str, frozenset[str]] = {}
        self.context_versions: dict[str, int] = {}
        self.pending: dict[str, PendingAction] = {}
        self.seen_action_ids: set[str] = set()

    def reservations(self) -> frozenset[str]:
        return frozenset(
            action_id
            for action_id, item in self.pending.items()
            if item.status == 'accepted' and item.action.target
        )

    def ensure_claims_from_physical(self, session_id: str) -> frozenset[str]:
        physical = self.index.session_physical_tiers(session_id)
        if session_id not in self.claimed_tiers:
            self.claimed_tiers[session_id] = physical
        else:
            self.claimed_tiers[session_id] = self.claimed_tiers[session_id] | physical
        return self.claimed_tiers[session_id]

    def accept(self, action: Action) -> ActionResult:
        if action.action_id in self.seen_action_ids:
            if action.action_id in self.pending:
                return ActionResult(action.action_id, 'accepted', 'duplicate')
            return ActionResult(action.action_id, 'rejected', 'already_finished')
        self.seen_action_ids.add(action.action_id)

        if action.kind == 'cancel':
            return self._accept_cancel(action)

        key = action.session_id
        self.context_versions.setdefault(key, action.context_version)
        if self.context_versions.get(key, 0) > action.context_version:
            return ActionResult(action.action_id, 'rejected', 'stale_context_version')

        self.ensure_claims_from_physical(key)
        entry = self.index.session_entry(key, claimed_tiers=self.claimed_tiers.get(key))
        if entry is None or entry.cache_key != action.cache_key:
            return ActionResult(action.action_id, 'rejected', 'prefix_not_present')
        if action.kind in ('demote', 'release') and key in self.engine.inflight_sessions:
            return ActionResult(action.action_id, 'rejected', 'engine_reference_protected')
        if action.source is not None and entry is not None and action.source not in entry.tiers:
            return ActionResult(action.action_id, 'rejected', 'source_not_present')

        if action.kind == 'prefetch':
            return self._accept_prefetch(action)
        if action.kind == 'demote':
            return self._accept_demote(action)
        if action.kind == 'release':
            return self._accept_release(action)
        if action.kind == 'retain':
            return self._accept_retain(action)
        return ActionResult(action.action_id, 'rejected', f'unsupported_kind:{action.kind}')

    def _track(self, action: Action, *, note: str = '', warming_request_id: str | None = None) -> ActionResult:
        self.pending[action.action_id] = PendingAction(
            action=action,
            status='accepted',
            warming_request_id=warming_request_id,
            accepted_at=self.clock(),
            note=note,
        )
        return ActionResult(action.action_id, 'accepted', note)

    def _accept_prefetch(self, action: Action) -> ActionResult:
        if action.target and action.target != 'gpu':
            return ActionResult(action.action_id, 'rejected', 'prefetch_target_must_be_gpu')
        claims = self.ensure_claims_from_physical(action.session_id)
        if 'gpu' in claims and self.index.covers_extent(action.session_id, MEDIUM_GPU):
            return self._track(action, note='already_on_gpu')
        try:
            result = self.engine.warm(
                action.session_id,
                kv_transfer_params={
                    'kv_load_tiers': [
                        {'medium': 'CPU', 'locality': 'LOCAL'},
                        {'medium': 'STORAGE', 'locality': 'LOCAL'},
                    ],
                },
            )
        except ValueError as exc:
            return ActionResult(action.action_id, 'rejected', str(exc))
        except RuntimeError as exc:
            return ActionResult(action.action_id, 'rejected', f'warm_failed:{exc}')
        return self._track(action, note='warming', warming_request_id=result.request_id)

    def _accept_demote(self, action: Action) -> ActionResult:
        source = action.source
        target = action.target
        if source is None or target is None:
            return ActionResult(action.action_id, 'rejected', 'demote_requires_source_and_target')
        if source == 'gpu' and target == 'cpu':
            if not self.index.covers_extent(action.session_id, MEDIUM_CPU):
                try:
                    self.engine.warm(action.session_id)
                except Exception as exc:
                    return ActionResult(action.action_id, 'rejected', f'cpu_replica_unavailable:{exc}')
            return self._track(action, note='logical_gpu_release')
        if source == 'cpu' and target == 'ssd':
            if not self.index.covers_extent(action.session_id, MEDIUM_STORAGE):
                return ActionResult(action.action_id, 'rejected', 'ssd_replica_unavailable')
            return self._track(action, note='logical_cpu_release')
        if source == 'gpu' and target == 'ssd':
            return ActionResult(action.action_id, 'rejected', 'direct_gpu_to_ssd_unsupported')
        return ActionResult(action.action_id, 'rejected', f'unsupported_demote:{source}->{target}')

    def _accept_release(self, action: Action) -> ActionResult:
        if self.engine.enable_kv_hints and action.source in (None, 'cpu'):
            try:
                self.engine.warm(
                    action.session_id,
                    kv_hints=build_cpu_release_hints(action.session_id),
                )
            except Exception:
                pass
        return self._track(action, note='logical_release')

    def _accept_retain(self, action: Action) -> ActionResult:
        if not self.engine.enable_kv_hints:
            return ActionResult(
                action.action_id,
                'rejected',
                'kv_hints_unavailable_use_route_b_or_enable_kv_hints',
            )
        if action.lease_until is None:
            return ActionResult(action.action_id, 'rejected', 'retain_requires_lease_until')
        ttl = max(0.0, float(action.lease_until) - self.clock())
        try:
            self.engine.warm(
                action.session_id,
                kv_hints=build_cpu_retain_hints(action.session_id, ttl),
            )
        except Exception as exc:
            return ActionResult(action.action_id, 'rejected', f'retain_failed:{exc}')
        return self._track(action, note='cpu_retain_hint')

    def _accept_cancel(self, action: Action) -> ActionResult:
        target_id = action.cancels_action_id
        if not target_id:
            return ActionResult(action.action_id, 'rejected', 'cancel_requires_target')
        pending = self.pending.get(target_id)
        if pending is None:
            return self._track(action, note='target_already_gone')
        if pending.warming_request_id:
            self.engine.abort(pending.warming_request_id)
        pending.status = 'cancelled'
        return self._track(action, note='cancel_queued')

    def progress(self) -> list[ActionResult]:
        """Advance accepted work to terminal results based on KV index / timeouts."""
        finished: list[ActionResult] = []
        now = self.clock()
        for action_id, item in list(self.pending.items()):
            action = item.action
            if item.status == 'cancelled' and action.kind != 'cancel':
                finished.append(ActionResult(action_id, 'cancelled', item.note))
                self.pending.pop(action_id, None)
                continue

            if action.kind == 'cancel':
                target = action.cancels_action_id
                if target in self.pending:
                    victim = self.pending.pop(target)
                    if victim.warming_request_id:
                        self.engine.abort(victim.warming_request_id)
                finished.append(ActionResult(action_id, 'completed', item.note))
                self.pending.pop(action_id, None)
                continue

            if action.kind == 'prefetch':
                if self.index.covers_extent(action.session_id, MEDIUM_GPU):
                    physical = self.index.session_physical_tiers(action.session_id)
                    claims = self.claimed_tiers.get(action.session_id, frozenset())
                    self.claimed_tiers[action.session_id] = claims | frozenset({'gpu'}) | physical
                    finished.append(ActionResult(action_id, 'completed', 'gpu_extent_ready'))
                    self.pending.pop(action_id, None)
                elif now - item.accepted_at > self.prefetch_timeout_s:
                    finished.append(ActionResult(action_id, 'rejected', 'prefetch_timeout'))
                    self.pending.pop(action_id, None)
                continue

            if action.kind == 'demote':
                source, target = action.source, action.target
                assert source and target
                medium = {'cpu': MEDIUM_CPU, 'ssd': MEDIUM_STORAGE, 'gpu': MEDIUM_GPU}[target]
                if not self.index.covers_extent(action.session_id, medium):
                    if now - item.accepted_at > self.prefetch_timeout_s:
                        finished.append(ActionResult(action_id, 'rejected', 'demote_target_missing'))
                        self.pending.pop(action_id, None)
                    continue
                claims = set(self.claimed_tiers.get(action.session_id, frozenset()))
                claims.discard(source)
                claims.add(target)
                self.claimed_tiers[action.session_id] = frozenset(claims)
                finished.append(ActionResult(action_id, 'completed', item.note or 'demoted'))
                self.pending.pop(action_id, None)
                continue

            if action.kind == 'release':
                claims = set(self.claimed_tiers.get(action.session_id, frozenset()))
                if action.source:
                    claims.discard(action.source)
                else:
                    claims.clear()
                self.claimed_tiers[action.session_id] = frozenset(claims)
                finished.append(ActionResult(action_id, 'completed', item.note or 'released'))
                self.pending.pop(action_id, None)
                continue

            if action.kind == 'retain':
                finished.append(ActionResult(action_id, 'completed', item.note or 'retained'))
                self.pending.pop(action_id, None)
                continue

        return finished
