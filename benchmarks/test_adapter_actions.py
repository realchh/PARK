"""PARK adapter regression tests with synthetic engine events and HTTP responses."""
from __future__ import annotations

import json
import sys
import threading
import unittest
from contextlib import nullcontext
from email.message import Message
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapter.actions import ActionExecutor
from adapter.contract import BYTES_PER_TOKEN, Action
from adapter.engine import EngineProxy, ForwardResult
from adapter.eviction import EvictionMailbox, atomic_json
from adapter.kv_index import MEDIUM_CPU, MEDIUM_GPU, MEDIUM_STORAGE, KvEventIndex
from adapter.kv_subscriber import KvEventSubscriber
from adapter.loop import ControlLoop
from adapter.snapshot import SnapshotBuilder


def stored(session_id, hashes, *, medium=MEDIUM_GPU, parent=None, block_size=16):
    return SimpleNamespace(
        __struct_tag__='BlockStored', block_hashes=hashes, parent_block_hash=parent,
        block_size=block_size, medium=medium, session_id=session_id,
    )


def removed(hashes, *, medium=MEDIUM_GPU):
    return SimpleNamespace(__struct_tag__='BlockRemoved', block_hashes=hashes, medium=medium)


class RecordingEngine(EngineProxy):
    def __init__(self):
        super().__init__(model='test')
        self.started = threading.Event()
        self.finish = threading.Event()
        self.aborts = []
        self.abort_succeeded = True
        self.finish_reason = 'length'
        self.cached_tokens = 32
        self.foreground = threading.Event()

    def forward_prepared(self, payload, request_id, session_id, prompt, *, internal=False, track_inflight=True):
        if internal:
            self.started.set()
            if not self.finish.wait(2):
                raise AssertionError('test warmup was not released')
        else:
            self.foreground.set()
        return ForwardResult(
            {'choices': [{'finish_reason': self.finish_reason}],
             'usage': {'prompt_tokens_details': {'cached_tokens': self.cached_tokens}}},
            request_id, session_id, prompt, internal,
        )

    def abort(self, request_id):
        self.aborts.append(request_id)
        return self.abort_succeeded


class KvIndexTests(unittest.TestCase):
    def test_complete_replica_requires_all_blocks(self):
        index = KvEventIndex()
        index.apply_batch([
            stored('s1', ['h0', 'h1']),
            stored('s1', ['h0', 'h1'], medium=MEDIUM_CPU),
            stored('s1', ['h0'], medium=MEDIUM_STORAGE),
        ], ts=10.0)
        entry = index.session_entry('s1')
        self.assertEqual(entry.tokens, 32)
        self.assertEqual(entry.size_bytes, 32 * BYTES_PER_TOKEN)
        self.assertEqual(entry.cache_key, 'h1')
        self.assertEqual(entry.tiers, frozenset({'gpu', 'cpu'}))

    def test_reuse_does_not_duplicate_occupancy_or_survive_removal(self):
        index = KvEventIndex()
        index.apply_batch([stored('s1', ['h0']), stored('s2', ['h0'])])
        self.assertEqual(index.resident_bytes()['gpu'], 16 * BYTES_PER_TOKEN)
        index.apply_batch([removed(['h0'])])
        self.assertEqual(index.resident_bytes()['gpu'], 0)
        self.assertIsNone(index.session_entry('s1'))
        self.assertIsNone(index.session_entry('s2'))

    def test_reannounced_suffix_preserves_immutable_token_extent(self):
        index = KvEventIndex()
        index.apply_batch([stored('sess', ['a', 'b', 'c'], block_size=64)])
        index.apply_batch([stored('sess', ['c'], parent='b', block_size=32)])
        self.assertEqual(index.session_entry('sess').tokens, 192)
        index.apply_batch([stored('sess', ['d'], parent='a', block_size=32)])
        self.assertEqual(index.session_entry('sess').tokens, 96)
        self.assertEqual(index.session_entry('sess').cache_key, 'd')

    def test_evicted_prefixes_and_empty_sessions_are_pruned(self):
        index = KvEventIndex()
        for i in range(100):
            sid, key = f'session-{i}', f'hash-{i}'
            index.apply_batch([stored(sid, [key])])
            index.apply_batch([removed([key])])
        self.assertEqual(index.known_sessions(), [])
        self.assertEqual(index._prefixes, {})
        self.assertEqual(index._prefix_children, {})
        self.assertEqual(index._sessions_by_hash, {})

    def test_shared_root_does_not_keep_evicted_session_tails(self):
        index = KvEventIndex()
        index.apply_batch([stored('root-owner', ['root'])])
        for i in range(1000):
            tail = f'tail-{i}'
            index.apply_batch([stored(f'session-{i}', [tail], parent='root')])
            self.assertIsNone(index.exclusive_hashes('root-owner'))
            index.apply_batch([removed([tail])])
        self.assertEqual(index.known_sessions(), ['root-owner'])
        self.assertEqual(index.exclusive_hashes('root-owner'), ['root'])
        self.assertEqual(index._prefixes, {'root': (None, 16)})
        self.assertEqual(index._prefix_children, {})

    def test_tip_removal_preserves_backing_replica_and_same_batch_reannouncement(self):
        index = KvEventIndex()
        index.apply_batch([stored('sess', ['a', 'b']), stored('sess', ['a', 'b'], medium=MEDIUM_CPU)])
        index.apply_batch([removed(['b'], medium=MEDIUM_CPU), stored(None, ['b'], medium=MEDIUM_CPU, parent='a')])
        self.assertEqual(index.session_entry('sess').tiers, {'gpu', 'cpu'})
        index.apply_batch([removed(['b'])])
        self.assertEqual(index.session_entry('sess').tiers, {'cpu'})
        index.apply_batch([removed(['b'], medium=MEDIUM_CPU)])
        self.assertEqual(index.known_sessions(), [])
        self.assertNotIn('b', index._prefixes)

    def test_pruning_keeps_ancestors_of_resident_descendants(self):
        index = KvEventIndex()
        index.apply_batch([stored(None, ['a', 'b'])])
        index.apply_batch([removed(['a'])])
        self.assertIn('a', index._prefixes)
        index.apply_batch([stored('sess', ['c'], parent='b'), stored(None, ['a'])])
        self.assertEqual(index.session_entry('sess').tokens, 48)
        index.apply_batch([stored(None, ['d'], parent='c')])
        index.apply_batch([removed(['c'])])
        self.assertEqual(index.known_sessions(), [])
        self.assertIn('c', index._prefixes)
        index.apply_batch([stored(None, ['c'], parent='b'), stored('descendant', ['e'], parent='d')])
        self.assertEqual(index.session_entry('descendant').tokens, 80)
        index.apply_batch([SimpleNamespace(__struct_tag__='AllBlocksCleared')])
        self.assertEqual(index.known_sessions(), [])
        self.assertEqual(index._prefixes, {})

    def test_reparenting_can_prune_an_unused_alias(self):
        index = KvEventIndex()
        index.apply_batch([stored(None, ['a', 'b'], block_size=32)])
        index.apply_batch([removed(['a'])])
        index.apply_batch([stored('sess', ['b'], block_size=64)])
        self.assertNotIn('a', index._prefixes)
        self.assertEqual(index.session_entry('sess').tokens, 64)


class ActionExecutorTests(unittest.TestCase):
    def setUp(self):
        self.index = KvEventIndex()
        self.index.apply_batch([stored('sess', ['a', 'b']), stored('sess', ['a', 'b'], medium=MEDIUM_CPU)])
        self.engine = RecordingEngine()
        self.engine.remember_prompt('sess', list(range(32)), model='test')
        self.executor = ActionExecutor(self.index, self.engine)
        self.addCleanup(self.executor.close)
        self.addCleanup(self.engine.finish.set)

    def _action(self, **kwargs):
        fields = dict(
            action_id='act-1', kind='demote', session_id='sess', context_version=0, cache_key='b',
            source='gpu', target='cpu', size_bytes=32 * BYTES_PER_TOKEN, tokens=32,
            reason='test', issued_at=0,
        )
        fields.update(kwargs)
        return Action(**fields)

    def _prefetch(self):
        self.index.apply_batch([removed(['a', 'b'])])
        result = self.executor.accept(self._action(action_id='pf', kind='prefetch', source='cpu', target='gpu'))
        self.assertEqual(result.status, 'accepted')
        self.assertTrue(self.engine.started.wait(1))
        return self.executor.pending['pf']

    def _cancel(self):
        result = self.executor.accept(self._action(
            action_id='cancel', kind='cancel', source=None, target=None, cancels_action_id='pf',
        ))
        self.assertEqual(result.status, 'accepted')
        return self.executor.pending['cancel']

    def test_stock_http_rejects_demotion_and_release(self):
        for action in (self._action(), self._action(action_id='release', kind='release', target=None)):
            with self.subTest(action=action.kind):
                result = self.executor.accept(action)
                self.assertEqual(result.status, 'rejected')
                self.assertEqual(result.reason, 'per_prefix_eviction_unavailable')
        self.assertEqual(self.executor.progress(), [])
        self.assertEqual(self.index.session_physical_tiers('sess'), frozenset({'gpu', 'cpu'}))

    def test_backed_eviction_waits_for_block_removal(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.executor.eviction = EvictionMailbox(root)
            self.assertEqual(self.executor.accept(self._action()).status, 'accepted')
            job = self.executor.pending['act-1'].eviction_job
            self.assertEqual(json.loads((root / f'{job}.request').read_text())['hashes'], ['a', 'b'])
            atomic_json(root / f'{job}.result', {'reason': 'evicted_gpu_prefix', 'blocks': 2})
            self.assertEqual(self.executor.progress(), [])
            self.index.apply_batch([removed(['a', 'b'])])
            self.assertEqual(self.executor.progress()[0].status, 'completed')

    def test_gpu_release_timeout_withdraws_only_unclaimed_commands(self):
        clock = [0.0]
        self.executor.clock = lambda: clock[0]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.executor.eviction = EvictionMailbox(root)
            release = self._action(action_id='release', kind='release', target=None)
            self.assertEqual(self.executor.accept(release).status, 'accepted')
            job = self.executor.pending['release'].eviction_job
            clock[0] = 180.
            result, = self.executor.progress()
            self.assertEqual((result.status, result.reason), ('rejected', 'eviction_queue_timeout'))
            self.assertFalse((root / f'{job}.request').exists())
            self.assertEqual(self.executor.pending, {})
            self.assertIn('gpu', self.index.session_physical_tiers('sess'))

            release = self._action(action_id='claimed', kind='release', target=None)
            self.assertEqual(self.executor.accept(release).status, 'accepted')
            job = self.executor.pending['claimed'].eviction_job
            (root / f'{job}.request').rename(root / f'{job}.claimed')
            clock[0] += 180.
            self.assertEqual(self.executor.progress(), [])
            self.index.apply_batch([removed(['a', 'b'])])
            atomic_json(root / f'{job}.result', {'reason': 'evicted_gpu_prefix', 'blocks': 2})
            self.assertEqual(self.executor.progress()[0].status, 'completed')

    def test_failed_pressure_cleans_up_both_completion_paths(self):
        self.executor.eviction = object()
        for stream in (False, True):
            with self.subTest(stream=stream):
                events = []
                holds = []

                def pressure(tier, size, **kwargs):
                    holds.append(size)
                    if size:
                        raise TimeoutError('pressure reply lost')
                    return []

                client = SimpleNamespace(post_engine_event=lambda event: events.append(event) or [],
                                         post_snapshot=lambda snapshot: [], post_pressure=pressure)
                snapshots = SnapshotBuilder(self.index, gpu_capacity_bytes=10**9, cpu_capacity_bytes=10**9)
                loop = ControlLoop(client, self.engine, self.index, snapshots, self.executor)
                body = {'user': 'user', 'request_id': 'demand', 'prompt': [1]}
                with self.assertRaisesRegex(TimeoutError, 'pressure reply lost'):
                    if stream:
                        with loop.stream_completion(body):
                            self.fail('Failed admission must not open a stream.')
                    else:
                        loop.handle_completion(body)
                self.assertEqual([(event.kind, event.request_id) for event in events],
                                 [('request_started', 'demand'), ('request_finished', 'demand')])
                self.assertEqual(holds, [64 * BYTES_PER_TOKEN, 0])
                self.assertEqual(loop._admission_holds, {})
                self.assertEqual(self.engine.inflight_sessions, set())
                self.assertFalse(self.engine.foreground.is_set())

    def test_lost_start_and_finish_replies_leave_cleanup_retryable(self):
        calls = []

        def post_event(event):
            calls.append(event)
            if len(calls) == 1:
                raise TimeoutError('start reply lost')
            if len(calls) == 2:
                raise TimeoutError('finish reply lost')
            return []

        client = SimpleNamespace(post_engine_event=post_event, post_snapshot=lambda snapshot: [],
                                 post_pressure=lambda *args, **kwargs: [], get_actions=lambda: [])
        snapshots = SnapshotBuilder(self.index, gpu_capacity_bytes=10**9, cpu_capacity_bytes=10**9)
        loop = ControlLoop(client, self.engine, self.index, snapshots, self.executor)
        with self.assertRaisesRegex(TimeoutError, 'start reply lost'):
            loop.handle_completion({'user': 'user', 'request_id': 'demand', 'prompt': [1]})
        self.assertEqual(self.engine.inflight_sessions, set())
        loop.poll_kv_events(SimpleNamespace(poll=lambda: False))
        self.assertEqual([event.kind for event in calls], ['request_started', 'request_finished', 'request_finished'])
        self.assertIs(calls[1], calls[2])
        self.assertFalse(loop._pending_finishes)

    def test_stream_preserves_tokens_and_recovers_lifecycle_when_client_stops(self):
        controller = SimpleNamespace(events=[], post_snapshot=lambda snapshot: [],
                                     post_pressure=lambda *args, **kwargs: [])
        controller.post_engine_event = lambda event: controller.events.append(event.kind) or []
        snapshot = SnapshotBuilder(self.index, gpu_capacity_bytes=10**9, cpu_capacity_bytes=10**9)
        loop = ControlLoop(controller, self.engine, self.index, snapshot, self.executor)
        response = BytesIO(b'data: {"choices":[{"token_ids":[7]}]}\n\ndata: [DONE]\n\n')
        response.headers = Message()
        response.headers['Content-Type'] = 'text/event-stream'
        with patch.object(self.engine, 'open_prepared', return_value=nullcontext(response)):
            with loop.stream_completion({'user': 's', 'prompt': [1], 'stream': True}) as frames:
                self.assertIn(b'"token_ids":[7]', next(frames))
                self.assertEqual(controller.events, ['request_started'])
                self.assertIn(b'[DONE]', b''.join(frames))
        self.assertEqual(controller.events, ['request_started', 'request_finished'])
        self.assertEqual(self.engine.sessions['s'].prompt_token_ids, [1, 7])

    def test_foreground_completion_can_pass_a_blocked_warmup(self):
        controller = SimpleNamespace(
            post_engine_event=lambda event: [], post_snapshot=lambda snapshot: [],
            post_pressure=lambda *args, **kwargs: [],
        )
        snapshot = SnapshotBuilder(self.index, gpu_capacity_bytes=10**9, cpu_capacity_bytes=10**9)
        loop = ControlLoop(controller, self.engine, self.index, snapshot, self.executor)
        action = self._prefetch()
        worker = threading.Thread(target=loop.handle_completion, args=({'user': 'user', 'prompt': [1]},))
        worker.start()
        self.addCleanup(worker.join, 2)
        self.assertTrue(self.engine.foreground.wait(1))
        self.assertFalse(action.warm.done())
        worker.join(1)
        self.assertFalse(worker.is_alive())

    def test_prefetch_waits_for_gpu_residency_after_warm_finishes(self):
        action = self._prefetch()
        self.assertEqual(self.executor.progress(), [])
        self.engine.finish.set()
        action.warm.result(timeout=1)
        self.assertEqual(self.executor.progress(), [])
        self.index.apply_batch([stored('sess', ['a', 'b'])])
        self.assertEqual(self.executor.progress()[0].status, 'completed')

    def test_replaced_prefix_cannot_complete_original_prefetch(self):
        action = self._prefetch()
        self.index.apply_batch([stored('sess', ['c', 'd'])])
        self.engine.finish.set()
        action.warm.result(timeout=1)
        result = self.executor.progress()[0]
        self.assertEqual(result.status, 'rejected')
        self.assertEqual(result.reason, 'prefetch_prefix_changed')

    def test_recomputed_prefix_does_not_count_as_prefetch(self):
        pending = self._prefetch()
        self.engine.cached_tokens = 0
        self.index.apply_batch([stored('sess', ['a', 'b'])])
        self.engine.finish.set()
        pending.warm.result(timeout=1)
        result = self.executor.progress()[0]
        self.assertEqual((result.status, result.reason), ('rejected', 'prefetch_cache_reuse_unconfirmed'))

    def test_prefetch_only_uses_the_selected_source(self):
        self.index.apply_batch([removed(['a', 'b']), stored('sess', ['a', 'b'], medium=MEDIUM_STORAGE)])
        with patch.object(self.engine, 'prepare_warm', wraps=self.engine.prepare_warm) as prepare:
            result = self.executor.accept(self._action(kind='prefetch', source='ssd', target='gpu'))
        self.assertEqual(result.status, 'accepted')
        self.assertEqual(prepare.call_args.kwargs['kv_transfer_params']['kv_load_tiers'],
                         [{'medium': 'STORAGE', 'locality': 'LOCAL'}])
        self.assertEqual(prepare.call_args.kwargs['prefix_tokens'], 32)

    def test_cancel_waits_for_upstream_terminal_response(self):
        warm = self._prefetch()
        cancel = self._cancel()
        self.assertTrue(cancel.abort.result(timeout=1))
        self.assertEqual(self.engine.aborts, [warm.request_id])
        self.assertEqual(self.executor.progress(), [])
        self.assertIn('pf', self.executor.pending)
        self.engine.finish_reason = 'abort'
        self.engine.finish.set()
        warm.warm.result(timeout=1)
        self.assertEqual(self.executor.progress()[0].status, 'completed')
        self.assertEqual(self.executor.pending, {})

    def test_failed_abort_keeps_original_pending(self):
        self.engine.abort_succeeded = False
        self._prefetch()
        cancel = self._cancel()
        self.assertFalse(cancel.abort.result(timeout=1))
        result = self.executor.progress()[0]
        self.assertEqual(result.status, 'rejected')
        self.assertEqual(result.reason, 'warmup_abort_rejected')
        self.assertIn('pf', self.executor.pending)

    def test_natural_completion_after_abort_ack_is_not_cancel_success(self):
        warm = self._prefetch()
        cancel = self._cancel()
        self.assertTrue(cancel.abort.result(timeout=1))
        self.index.apply_batch([stored('sess', ['a', 'b'])])
        self.engine.finish.set()
        warm.warm.result(timeout=1)
        results = {result.action_id: result.status for result in self.executor.progress()}
        self.assertEqual(results, {'cancel': 'rejected', 'pf': 'completed'})

    def test_abort_sends_the_external_engine_request_id(self):
        proxy = EngineProxy()
        with patch('adapter.engine.urllib.request.urlopen', return_value=BytesIO(b'')) as send:
            self.assertTrue(proxy.abort('park-warm-test'))
        request = send.call_args.args[0]
        self.assertTrue(request.full_url.endswith('/inference/v1/abort_requests'))
        self.assertEqual(json.loads(request.data), {'request_ids': ['cmpl-park-warm-test-0']})

    def test_retain_rejected_without_kv_hints(self):
        result = self.executor.accept(self._action(kind='retain', source='gpu', target=None, lease_until=200.0))
        self.assertEqual(result.status, 'rejected')
        self.assertIn('kv_hints', result.reason)

    def test_duplicate_prefetch_has_one_warmup(self):
        pending = self._prefetch()
        duplicate = self.executor.accept(self._action(action_id='pf', kind='prefetch', source='cpu', target='gpu'))
        self.assertEqual(duplicate.reason, 'duplicate')
        self.assertIs(self.executor.pending['pf'], pending)


class SnapshotTests(unittest.TestCase):
    def test_snapshots_count_incomplete_extents_without_changing_unchanged_revision(self):
        index = KvEventIndex()
        index.apply_batch([stored('s1', ['a', 'b']), stored('s1', ['a'], medium=MEDIUM_CPU)])
        budget = 10 * 16 * BYTES_PER_TOKEN
        builder = SnapshotBuilder(index, gpu_capacity_bytes=budget, cpu_capacity_bytes=budget)
        params = dict(inflight_sessions=set(), now=2.0, context_versions={})
        snapshot = builder.build(**params)
        self.assertEqual(snapshot.caches[0].tiers, frozenset({'gpu'}))
        self.assertEqual(snapshot.gpu_free_bytes, budget - 32 * BYTES_PER_TOKEN)
        self.assertEqual(snapshot.cpu_free_bytes, budget - 16 * BYTES_PER_TOKEN)
        self.assertEqual(snapshot.reserved_action_ids, frozenset())
        self.assertIs(builder.build(**params), snapshot)
        index.apply_batch([removed(['a'])])
        self.assertEqual(builder.build(**params).gpu_free_bytes, budget - 16 * BYTES_PER_TOKEN)


class SubscriberTests(unittest.TestCase):
    def test_requires_tagged_probe_event_and_tracks_sequence(self):
        try:
            import msgspec
            import zmq
            from vllm.distributed.kv_events import BlockStored, KVEventBatch
        except ImportError as exc:
            self.skipTest(str(exc))

        index = KvEventIndex()
        subscriber = KvEventSubscriber(index, probe_session='probe')

        def frame(sequence, session_id, block_hash):
            event = BlockStored(
                block_hashes=[block_hash], parent_block_hash=None, token_ids=[1] * 16,
                block_size=16, lora_id=None, medium=MEDIUM_GPU, lora_name=None, session_id=session_id,
            )
            return [b'kv-events', sequence.to_bytes(8, 'big'), msgspec.msgpack.encode(KVEventBatch(0.0, [event]))]

        with patch('zmq.Context.instance') as context:
            recv = context.return_value.socket.return_value.recv_multipart
            recv.side_effect = [frame(0, 'other', b'other'), zmq.Again(), frame(1, 'probe', b'probe'), zmq.Again(),
                                frame(3, 'other', b'other')]
            subscriber.start()
            self.addCleanup(subscriber.close)
            self.assertTrue(subscriber.poll())
            self.assertFalse(subscriber.saw_session_event)
            self.assertTrue(subscriber.poll())
            self.assertTrue(subscriber.saw_session_event)
            self.assertIsNone(index.session_entry('probe'))
            self.assertEqual(index.resident_bytes()['gpu'], 32 * BYTES_PER_TOKEN)
            with self.assertRaisesRegex(RuntimeError, 'sequence gap'):
                subscriber.poll()


if __name__ == '__main__':
    unittest.main()
