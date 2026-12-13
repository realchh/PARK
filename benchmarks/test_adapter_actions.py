"""Unit tests for the PARK vLLM adapter action executor and KV index (no GPU)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapter.actions import ActionExecutor
from adapter.contract import BYTES_PER_TOKEN, Action
from adapter.engine import EngineProxy
from adapter.kv_index import MEDIUM_CPU, MEDIUM_GPU, MEDIUM_STORAGE, KvEventIndex
from adapter.snapshot import SnapshotBuilder


class FakeClock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now


def stored(session_id, hashes, *, medium=MEDIUM_GPU, parent=None, block_size=16, tokens=None):
    token_ids = tokens if tokens is not None else list(range(len(hashes) * block_size))
    return SimpleNamespace(
        __struct_tag__='BlockStored',
        block_hashes=hashes,
        parent_block_hash=parent,
        token_ids=token_ids,
        block_size=block_size,
        medium=medium,
        session_id=session_id,
        lora_id=None,
        lora_name=None,
    )


class RecordingEngine(EngineProxy):
    def __init__(self):
        super().__init__('http://127.0.0.1:9/v1/completions', model='test')
        self.warms = []
        self.aborts = []

    def warm(self, session_id, *, max_tokens=1, kv_transfer_params=None, kv_hints=None):
        self.warms.append({
            'session_id': session_id,
            'kv_transfer_params': kv_transfer_params,
            'kv_hints': kv_hints,
        })
        from adapter.engine import ForwardResult
        return ForwardResult({'choices': [{'token_ids': [1]}]}, 'warm-1', session_id, [0, 1], True)

    def abort(self, request_id):
        self.aborts.append(request_id)
        return True


class KvIndexTests(unittest.TestCase):
    def test_complete_replica_requires_all_blocks(self):
        index = KvEventIndex()
        index.apply_batch([
            stored('s1', ['h0', 'h1'], medium=MEDIUM_GPU),
            stored('s1', ['h0', 'h1'], medium=MEDIUM_CPU),
            stored('s1', ['h0'], medium=MEDIUM_STORAGE),  # partial SSD
        ], ts=10.0)
        self.assertEqual(index.session_physical_tiers('s1'), frozenset({'gpu', 'cpu'}))
        entry = index.session_entry('s1')
        self.assertIsNotNone(entry)
        self.assertEqual(entry.tokens, 32)
        self.assertEqual(entry.size_bytes, 32 * BYTES_PER_TOKEN)
        self.assertEqual(entry.cache_key, 'h1')
        self.assertEqual(entry.tiers, frozenset({'gpu', 'cpu'}))

    def test_remove_drops_medium(self):
        index = KvEventIndex()
        index.apply_batch([stored('s1', ['h0'], medium=MEDIUM_GPU)], ts=1.0)
        index.apply_batch([SimpleNamespace(
            __struct_tag__='BlockRemoved', block_hashes=['h0'], medium=MEDIUM_GPU,
            group_idx=None, locality=None, ownership=None,
        )])
        self.assertEqual(index.session_physical_tiers('s1'), frozenset())


class ActionExecutorTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock(100.0)
        self.index = KvEventIndex()
        self.index.apply_batch([
            stored('sess', ['a', 'b'], medium=MEDIUM_GPU, tokens=list(range(32))),
            stored('sess', ['a', 'b'], medium=MEDIUM_CPU, tokens=list(range(32))),
        ], ts=50.0)
        self.engine = RecordingEngine()
        self.engine.remember_prompt('sess', list(range(32)), model='test')
        self.ex = ActionExecutor(self.index, self.engine, clock=self.clock)

    def _action(self, **kwargs):
        base = dict(
            action_id='act-1',
            kind='demote',
            session_id='sess',
            context_version=0,
            cache_key='b',
            source='gpu',
            target='cpu',
            size_bytes=32 * BYTES_PER_TOKEN,
            tokens=32,
            reason='test',
            issued_at=100.0,
        )
        base.update(kwargs)
        return Action(**base)

    def test_demote_gpu_to_cpu_is_logical(self):
        self.ex.ensure_claims_from_physical('sess')
        result = self.ex.accept(self._action())
        self.assertEqual(result.status, 'accepted')
        done = self.ex.progress()
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0].status, 'completed')
        self.assertEqual(self.ex.claimed_tiers['sess'], frozenset({'cpu'}))
        self.assertEqual(self.engine.warms, [])  # CPU already complete

    def test_prefetch_issues_warming_request(self):
        # Drop GPU residency so prefetch must warm.
        self.index.apply_batch([SimpleNamespace(
            __struct_tag__='BlockRemoved', block_hashes=['a', 'b'], medium=MEDIUM_GPU,
            group_idx=None, locality=None, ownership=None,
        )])
        self.ex.claimed_tiers['sess'] = frozenset({'cpu'})
        result = self.ex.accept(self._action(
            action_id='pf-1', kind='prefetch', source=None, target='gpu',
        ))
        self.assertEqual(result.status, 'accepted')
        self.assertEqual(len(self.engine.warms), 1)
        # Still waiting for GPU events.
        self.assertEqual(self.ex.progress(), [])
        # Simulate GPU restore.
        self.index.apply_batch([
            stored('sess', ['a', 'b'], medium=MEDIUM_GPU, tokens=list(range(32))),
        ], ts=110.0)
        done = self.ex.progress()
        self.assertEqual(done[0].status, 'completed')
        self.assertIn('gpu', self.ex.claimed_tiers['sess'])

    def test_retain_rejected_without_kv_hints(self):
        result = self.ex.accept(self._action(
            action_id='ret-1', kind='retain', source=None, target=None, lease_until=200.0,
        ))
        self.assertEqual(result.status, 'rejected')
        self.assertIn('kv_hints', result.reason)

    def test_retain_with_hints_enabled(self):
        self.engine.enable_kv_hints = True
        result = self.ex.accept(self._action(
            action_id='ret-2', kind='retain', source=None, target=None, lease_until=200.0,
        ))
        self.assertEqual(result.status, 'accepted')
        self.assertEqual(self.engine.warms[0]['kv_hints']['actions'][0]['action_type'], 'cpu.retain')
        done = self.ex.progress()
        self.assertEqual(done[0].status, 'completed')

    def test_release_clears_claims(self):
        self.ex.ensure_claims_from_physical('sess')
        self.ex.accept(self._action(action_id='rel-1', kind='release', source=None, target=None))
        done = self.ex.progress()
        self.assertEqual(done[0].status, 'completed')
        self.assertEqual(self.ex.claimed_tiers['sess'], frozenset())

    def test_cancel_aborts_warming(self):
        self.index.apply_batch([SimpleNamespace(
            __struct_tag__='BlockRemoved', block_hashes=['a', 'b'], medium=MEDIUM_GPU,
            group_idx=None, locality=None, ownership=None,
        )])
        self.ex.claimed_tiers['sess'] = frozenset({'cpu'})
        self.ex.accept(self._action(action_id='pf-2', kind='prefetch', source=None, target='gpu'))
        self.ex.accept(self._action(
            action_id='can-1', kind='cancel', source=None, target=None, cancels_action_id='pf-2',
        ))
        done = {r.action_id: r for r in self.ex.progress()}
        self.assertEqual(done['can-1'].status, 'completed')
        self.assertIn('warm-1', self.engine.aborts)

    def test_dedup_by_action_id(self):
        self.ex.ensure_claims_from_physical('sess')
        first = self.ex.accept(self._action())
        second = self.ex.accept(self._action())
        self.assertEqual(first.status, 'accepted')
        self.assertEqual(second.reason, 'duplicate')


class SnapshotTests(unittest.TestCase):
    def test_claims_hide_gpu_after_demote(self):
        index = KvEventIndex()
        index.apply_batch([
            stored('sess', ['a'], medium=MEDIUM_GPU),
            stored('sess', ['a'], medium=MEDIUM_CPU),
        ], ts=1.0)
        builder = SnapshotBuilder(
            index,
            gpu_capacity_bytes=10 * BYTES_PER_TOKEN * 16,
            cpu_capacity_bytes=10 * BYTES_PER_TOKEN * 16,
            calibration_id='test',
        )
        snap = builder.build(
            claimed_tiers={'sess': frozenset({'cpu'})},
            inflight_sessions=set(),
            reserved_action_ids=frozenset(),
            now=2.0,
        )
        self.assertEqual(len(snap.caches), 1)
        self.assertEqual(snap.caches[0].tiers, frozenset({'cpu'}))
        self.assertEqual(snap.gpu_free_bytes, snap.gpu_capacity_bytes)
        self.assertLess(snap.cpu_free_bytes, snap.cpu_capacity_bytes)


if __name__ == '__main__':
    unittest.main()
