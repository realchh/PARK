"""Opt-in vLLM 0.35 scheduler hook for backed, unreferenced GPU prefixes.

Commands run on the scheduler thread, before admission or the next schedule.
The private directory belongs to the launcher. No remote command endpoint is opened.
"""
import json
import logging
import os
from pathlib import Path

from vllm.v1.core.kv_cache_utils import get_block_hash, maybe_convert_block_hash
from vllm.v1.core.sched.scheduler import Scheduler

from .eviction import atomic_json
from .kv_index import _hash_key


logger = logging.getLogger(__name__)


class ParkScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.park_mailbox = Path(os.environ['PARK_EVICTION_MAILBOX'])
        if len(self.kv_cache_config.kv_cache_groups) != 1:
            raise ValueError('PARK GPU eviction currently requires a single KV cache group.')

    def _evict_gpu_prefix(self, hashes: list[str], incoming=None) -> tuple[str, int]:
        targets = set(hashes)
        pool = self.kv_cache_manager.block_pool
        candidates = {}
        cache = pool.cached_block_hash_to_block
        # vLLM can publish truncated integer hashes. Map them back on the
        # scheduler thread and reject ambiguous or multiply cached matches.
        for key in cache._cache:
            external_hash = _hash_key(maybe_convert_block_hash(get_block_hash(key)))
            if external_hash not in targets:
                continue
            if key in cache._dup_ids or external_hash in candidates:
                return 'ambiguous_gpu_block', 0
            candidates[external_hash] = cache.get_one_block(key)
        if not candidates:
            return 'gpu_prefix_absent', 0
        # Don't erase a block currently read by the model, a connector, or a
        # queued request. Include the new request before vLLM enqueues it.
        if any(block is None or block.ref_cnt or block.block_id in pool._reuse_watchers
               or pool.cached_block_hashes_by_block.get(block.block_id)
               for block in candidates.values()):
            return 'gpu_block_referenced', 0
        requests = list(self.requests.values())
        if incoming is not None:
            requests.append(incoming)
        if any(_hash_key(maybe_convert_block_hash(block_hash)) in candidates
               for request in requests for block_hash in request.block_hashes):
            return 'gpu_prefix_needed_by_request', 0
        ids = {block.block_id for block in candidates.values()}
        self.kv_cache_manager.evict_blocks(ids)
        return 'evicted_gpu_prefix', len(ids)

    def _park_evict_pending(self, incoming=None):
        for pending in sorted(self.park_mailbox.glob('*.request')):
            claimed = pending.with_suffix('.claimed')
            try:
                pending.replace(claimed)
            except FileNotFoundError:
                continue
            try:
                payload = json.loads(claimed.read_text())
                reason, count = self._evict_gpu_prefix(payload['hashes'], incoming)
            except (ValueError, KeyError, TypeError) as exc:
                reason, count = f'invalid_eviction_command:{exc}', 0
            atomic_json(pending.with_suffix('.result'), {'reason': reason, 'blocks': count})
            claimed.unlink()
            logger.info('PARK GPU eviction %s: %s (%s blocks)', pending.stem, reason, count)

    def add_request(self, request):
        self._park_evict_pending(request)
        return super().add_request(request)

    def schedule(self, throttle_prefills=False):
        self._park_evict_pending()
        return super().schedule(throttle_prefills)
