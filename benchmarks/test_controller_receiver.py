from dataclasses import asdict
import json
import socket
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.request import urlopen

from park import CacheEntry, Controller, HeuristicConfig
from park.fake_backend import FakeBackend, ManualClock
from park.receiver import ControllerServer, Handler, Router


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
        status = self.router.dispatch('GET', '/status')
        self.assertEqual(status['pending_actions'], 0)
        self.assertEqual(status['stats']['result_prefetch_completed'], 1)
        entry, = self.router.dispatch('GET', '/engine/snapshot')['caches']
        self.assertEqual(entry['cache_key'], 'prefix')
        self.assertEqual(entry['tiers'], ['cpu', 'gpu'])

    def test_signals_alone_never_create_cache_residency(self):
        body = dict(seq=0, session_id='a', kind='typing', category='activity', trace_time=10)
        self.assertEqual(self.router.dispatch('POST', '/events', body)['actions'], [])
        self.assertIsNone(self.controller.snapshot)
        self.assertEqual(self.router.dispatch('GET', '/status')['engine_snapshot_revision'], None)

    def test_idle_connection_and_partial_headers_time_out(self):
        self.assertEqual(Handler.timeout, 5)
        with patch.object(Handler, 'timeout', 0.1), \
                ControllerServer(('127.0.0.1', 0), self.router) as server:
            worker = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
            worker.start()
            try:
                for partial in (b'', b'GET /status HTTP/1.1\r\nHost: localhost\r\n'):
                    with self.subTest(partial=partial), \
                            socket.create_connection(server.server_address, timeout=2) as stalled:
                        if partial:
                            stalled.sendall(partial)
                        self.assertEqual(stalled.recv(1), b'')
                with urlopen(f'http://127.0.0.1:{server.server_port}/status', timeout=2) as response:
                    self.assertEqual(json.load(response)['pending_actions'], 0)
            finally:
                server.shutdown()
                worker.join()

    def test_reject_bad_routes_and_extra_oracle_fields(self):
        for path, body in [('/wrong', {}), ('/engine/events', dict(kind='typing')),
                           ('/events', dict(seq=0, session_id='a', kind='typing', category='activity',
                                            trace_time=1, signal_truth='correct'))]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.router.dispatch('POST', path, body)


if __name__ == '__main__':
    unittest.main()
