"""Execute PARK actions supported by the vLLM HTTP adapter."""
from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

from .contract import Action, ActionResult, CacheEntry
from .engine import EngineProxy, ForwardResult, build_cpu_retain_hints
from .eviction import EvictionMailbox
from .kv_index import KvEventIndex


@dataclass
class PendingAction:
    action: Action
    accepted_at: float
    warm: Future[ForwardResult] | None = None
    request_id: str | None = None
    abort: Future[bool] | None = None
    eviction_job: str | None = None


class ActionExecutor:
    def __init__(
        self,
        index: KvEventIndex,
        engine: EngineProxy,
        *,
        clock: Callable[[], float] = time.monotonic,
        prefetch_timeout_s: float = 120.0,
        eviction: EvictionMailbox | None = None,
    ):
        self.index = index
        self.engine = engine
        self.clock = clock
        self.prefetch_timeout_s = prefetch_timeout_s
        self.eviction = eviction
        self.context_versions: dict[str, int] = {}
        self.pending: dict[str, PendingAction] = {}
        self.seen_action_ids: set[str] = set()
        self._warmups = ThreadPoolExecutor(max_workers=2, thread_name_prefix='park-warm')
        self._aborts = ThreadPoolExecutor(max_workers=2, thread_name_prefix='park-abort')

    def close(self) -> None:
        self._warmups.shutdown(wait=False, cancel_futures=True)
        self._aborts.shutdown(wait=False, cancel_futures=True)

    def _entry_matches(self, action: Action, entry: CacheEntry | None) -> bool:
        return (
            entry is not None
            and entry.cache_key == action.cache_key
            and self.context_versions.get(action.session_id, entry.context_version) == action.context_version
            and entry.tokens == action.tokens
            and entry.size_bytes == action.size_bytes
        )

    def accept(self, action: Action) -> ActionResult:
        if action.action_id in self.seen_action_ids:
            if action.action_id in self.pending:
                return ActionResult(action.action_id, 'accepted', 'duplicate')
            return ActionResult(action.action_id, 'rejected', 'already_finished')
        self.seen_action_ids.add(action.action_id)

        if action.kind == 'cancel':
            return self._accept_cancel(action)

        entry = self.index.session_entry(action.session_id)
        if not self._entry_matches(action, entry):
            return ActionResult(action.action_id, 'rejected', 'prefix_not_present')
        if action.source is not None and action.source not in entry.tiers:
            return ActionResult(action.action_id, 'rejected', 'source_not_present')

        if action.kind in ('demote', 'release'):
            if self.eviction is None or action.source != 'gpu':
                return ActionResult(action.action_id, 'rejected', 'per_prefix_eviction_unavailable')
            if action.kind == 'demote' and action.target not in entry.tiers:
                return ActionResult(action.action_id, 'rejected', 'no_complete_backing_replica')
            if action.session_id in self.engine.inflight_sessions:
                return ActionResult(action.action_id, 'rejected', 'prefix_in_use')
            hashes = self.index.exclusive_hashes(action.session_id)
            if not hashes:
                return ActionResult(action.action_id, 'rejected', 'shared_prefix')
            job = self.eviction.submit(hashes)
            self.pending[action.action_id] = PendingAction(action, self.clock(), eviction_job=job)
            return ActionResult(action.action_id, 'accepted', 'gpu_eviction_queued')
        if action.kind == 'prefetch':
            if action.target != 'gpu':
                return ActionResult(action.action_id, 'rejected', 'prefetch_target_must_be_gpu')
            medium = {'cpu': 'CPU', 'ssd': 'STORAGE'}.get(action.source)
            if medium is None:
                return ActionResult(action.action_id, 'rejected', 'prefetch_source_must_be_cpu_or_ssd')
            if 'gpu' in entry.tiers:
                return ActionResult(action.action_id, 'rejected', 'already_gpu_resident')
            return self._start_warm(action, prefix_tokens=action.tokens, kv_transfer_params={
                'kv_load_tiers': [{'medium': medium, 'locality': 'LOCAL'}],
            })
        if action.kind == 'retain':
            if not self.engine.enable_kv_hints:
                return ActionResult(action.action_id, 'rejected', 'kv_hints_unavailable')
            if action.lease_until is None:
                return ActionResult(action.action_id, 'rejected', 'retain_requires_lease_until')
            ttl = max(0.0, action.lease_until - self.clock())
            return self._start_warm(action, kv_hints=build_cpu_retain_hints(action.session_id, ttl))
        return ActionResult(action.action_id, 'rejected', f'unsupported_kind:{action.kind}')

    def _start_warm(self, action: Action, **kwargs) -> ActionResult:
        try:
            prepared = self.engine.prepare_warm(action.session_id, **kwargs)
        except ValueError as exc:
            return ActionResult(action.action_id, 'rejected', str(exc))
        warm = self._warmups.submit(
            self.engine.forward_prepared, *prepared, internal=True, track_inflight=False,
        )
        self.pending[action.action_id] = PendingAction(
            action, self.clock(), warm=warm, request_id=prepared[1],
        )
        return ActionResult(action.action_id, 'accepted', 'warmup_scheduled')

    def _accept_cancel(self, action: Action) -> ActionResult:
        target_id = action.cancels_action_id
        if not target_id:
            return ActionResult(action.action_id, 'rejected', 'cancel_requires_target')
        target = self.pending.get(target_id)
        if target is not None and target.action.kind == 'cancel':
            return ActionResult(action.action_id, 'rejected', 'invalid_cancel_target')
        if target is not None and target.eviction_job is not None:
            if not self.eviction.withdraw(target.eviction_job):
                return ActionResult(action.action_id, 'rejected', 'eviction_already_claimed')
            # Keep the original pending until the cancellation acknowledgement.
            target.eviction_job = None
        cancellation = PendingAction(action, self.clock())
        if target is not None and target.warm is not None:
            if not target.warm.cancel() and not target.warm.done():
                cancellation.abort = self._aborts.submit(self.engine.abort, target.request_id)
        self.pending[action.action_id] = cancellation
        return ActionResult(action.action_id, 'accepted', 'cancel_requested')

    @staticmethod
    def _warm_finished_as_aborted(response: ForwardResult) -> bool:
        return any(choice.get('finish_reason') == 'abort' for choice in response.body.get('choices') or ())

    def _cancel_result(self, item: PendingAction) -> ActionResult | None:
        action = item.action
        target = self.pending.get(action.cancels_action_id)
        if target is None or target.warm is None or target.warm.cancelled():
            return ActionResult(action.action_id, 'completed', 'no_warmup_running')
        if item.abort is not None and not item.abort.done():
            return None
        if target.warm.done():
            try:
                if self._warm_finished_as_aborted(target.warm.result()):
                    return ActionResult(action.action_id, 'completed', 'warmup_aborted')
            except Exception:
                # The original action handles warm errors and ambiguous transport failures.
                pass
            return ActionResult(action.action_id, 'rejected', 'warmup_abort_unconfirmed')
        if item.abort is not None and not item.abort.result():
            return ActionResult(action.action_id, 'rejected', 'warmup_abort_rejected')
        # An HTTP acknowledgement can race ahead of request registration. Keep
        # the reservation until the targeted completion reports its outcome.
        return None

    def _warm_result(self, item: PendingAction) -> ActionResult | None:
        action = item.action
        if item.warm is not None:
            if not item.warm.done():
                return None
            try:
                response = item.warm.result()
            except RuntimeError as exc:
                return ActionResult(action.action_id, 'rejected', f'warmup_http_error:{exc}')
            if self._warm_finished_as_aborted(response):
                return ActionResult(action.action_id, 'cancelled', 'warmup_aborted')
            if action.kind == 'prefetch':
                usage = response.body.get('usage') or {}
                cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
                if type(cached) is not int or cached < action.tokens:
                    return ActionResult(action.action_id, 'rejected', 'prefetch_cache_reuse_unconfirmed')
        entry = self.index.session_entry(action.session_id)
        if not self._entry_matches(action, entry):
            return ActionResult(action.action_id, 'rejected', 'prefetch_prefix_changed')
        if action.kind == 'retain':
            return ActionResult(action.action_id, 'completed', 'cpu_retain_hint_sent')
        if 'gpu' in entry.tiers:
            return ActionResult(action.action_id, 'completed', 'gpu_extent_ready')
        if self.clock() - item.accepted_at >= self.prefetch_timeout_s:
            return ActionResult(action.action_id, 'rejected', 'prefetch_gpu_event_timeout')
        return None

    def _eviction_result(self, item: PendingAction) -> ActionResult | None:
        result = self.eviction.result(item.eviction_job)
        action = item.action
        expired = self.clock() - item.accepted_at >= self.prefetch_timeout_s
        if result is None:
            if expired and self.eviction.withdraw(item.eviction_job):
                return ActionResult(action.action_id, 'rejected', 'eviction_queue_timeout')
            # A claimed command can still mutate GPU state. Wait for its result.
            return None
        if result['reason'] not in ('evicted_gpu_prefix', 'gpu_prefix_absent'):
            self.eviction.forget(item.eviction_job)
            return ActionResult(action.action_id, 'rejected', result['reason'])
        entry = self.index.session_entry(action.session_id)
        if self._entry_matches(action, entry) and 'gpu' in entry.tiers:
            if not expired:
                return None
            self.eviction.forget(item.eviction_job)
            return ActionResult(action.action_id, 'rejected', 'eviction_event_timeout')
        self.eviction.forget(item.eviction_job)
        if action.kind == 'demote' and (not self._entry_matches(action, entry) or action.target not in entry.tiers):
            return ActionResult(action.action_id, 'rejected', 'backing_replica_changed')
        return ActionResult(action.action_id, 'completed', result['reason'])

    def progress(self) -> list[ActionResult]:
        """Reconcile cancellations before evaluating their original actions."""
        finished = []
        cancelling = set()
        for action_id, item in list(self.pending.items()):
            if item.action.kind != 'cancel':
                continue
            result = self._cancel_result(item)
            if result is None:
                cancelling.add(item.action.cancels_action_id)
                continue
            if result.status == 'completed':
                self.pending.pop(item.action.cancels_action_id, None)
            del self.pending[action_id]
            finished.append(result)

        for action_id, item in list(self.pending.items()):
            if item.action.kind == 'cancel' or action_id in cancelling:
                continue
            result = self._eviction_result(item) if item.eviction_job is not None else self._warm_result(item)
            if result is not None:
                del self.pending[action_id]
                finished.append(result)
        return finished
