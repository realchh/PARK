from dataclasses import asdict
import unittest

from park import CacheEntry, Controller, HeuristicConfig
from park.fake_backend import FakeBackend, ManualClock
from park.receiver import Router


class Costs:
    max_tokens = 1000

    def get(self, name, tokens):
        return .1 * tokens


class ReceiverTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock(100)
        self.controller = Controller(Costs(), HeuristicConfig(holding_price=0), self.clock)
        self.router = Router(self.controller, 'test-run')
        self.backend = FakeBackend(gpu_bytes=100, cpu_bytes=100, caches=[
            CacheEntry('a', 0, 'prefix', 100, 100, frozenset({'cpu'}))])

    def snapshot(self, value):
        result = asdict(value)
        result['caches'] = [{**asdict(c), 'tiers': list(c.tiers)} for c in value.caches]
        return result

    def test_emitter_to_controller_to_backend_handshake(self):
        self.router.dispatch('POST', '/engine/snapshot', self.snapshot(self.backend.snapshot()))
        body = dict(seq=0, session_id='a', kind='typing', category='activity', trace_time=123456)
        result = self.router.dispatch('POST', '/events', body)
        action, = self.controller.pending_actions
        self.assertEqual(result['actions'][0]['kind'], 'prefetch')
        self.assertEqual(self.router.dispatch('GET', '/actions')['actions'][0]['action_id'], action.action_id)
        ack, snap = self.backend.accept(action)
        self.router.dispatch('POST', '/engine/results', {**asdict(ack), 'snapshot': self.snapshot(snap)})
        self.assertEqual(self.router.dispatch('GET', '/actions')['actions'], [])
        self.assertEqual(len(self.controller.pending_actions), 1)
        done, snap = self.backend.finish(action.action_id)
        self.router.dispatch('POST', '/engine/results', {**asdict(done), 'snapshot': self.snapshot(snap)})
        self.assertEqual(self.router.dispatch('GET', '/status')['pending_actions'], 0)
        self.assertEqual(self.controller.snapshot.caches[0].tiers, {'gpu', 'cpu'})

    def test_signals_alone_never_create_cache_residency(self):
        body = dict(seq=0, session_id='a', kind='typing', category='activity', trace_time=10)
        self.assertEqual(self.router.dispatch('POST', '/events', body)['actions'], [])
        self.assertIsNone(self.controller.snapshot)
        self.assertEqual(self.router.dispatch('GET', '/status')['engine_snapshot_revision'], None)

    def test_reject_bad_routes_and_extra_oracle_fields(self):
        for path, body in [('/wrong', {}), ('/engine/events', dict(kind='typing')),
                           ('/events', dict(seq=0, session_id='a', kind='typing', category='activity',
                                            trace_time=1, signal_truth='correct'))]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.router.dispatch('POST', path, body)


if __name__ == '__main__':
    unittest.main()
