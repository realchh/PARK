import csv
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from emit_events import emit, http_sender, load_signals
from mock_receiver import Receiver

ROWS = [  # time, kind, sid, signal_truth
    (0.0, 'request', 'a', ''), (1.0, 'agent_tool', 'a', ''), (2.0, 'request', 'a', ''),
    (3.0, 'awaiting', 'a', 'correct'), (183.0, 'away', 'a', 'false_alarm'),
    (190.0, 'typing', 'a', 'correct'), (200.0, 'request', 'a', ''),
    (5.0, 'awaiting', 'b', 'correct'), (400.0, 'closed', 'b', 'unknown')]


class EmitterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.csv = Path(self.tmp.name) / 'events.csv'
        with self.csv.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['time', 'kind', 'sid', 'signal_truth'])
            w.writerows(ROWS)
        self.server = Receiver(0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f'http://127.0.0.1:{self.server.server_port}/events'

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def test_sends_only_signals_in_time_order_without_truth(self):
        signals = load_signals(self.csv)
        self.assertEqual([s.kind for s in signals],
                         ['agent_tool', 'awaiting', 'awaiting', 'away', 'typing', 'closed'])
        self.assertEqual(emit(signals, http_sender(self.url), speed=1e6)['sent'], 6)
        s = self.server.summary()
        self.assertEqual((s['received'], s['rejected']), (6, {}))
        self.assertEqual((s['missing_seq'], s['duplicate_seq'], s['out_of_order']), (0, 0, 0))
        self.assertEqual(s['by_kind'], {'agent_tool': 1, 'awaiting': 2, 'away': 1, 'typing': 1, 'closed': 1})
        self.assertTrue(all('signal_truth' not in r for r in self.server.records))
        self.assertEqual({r['category'] for r in self.server.records if r['kind'] in ('typing', 'away')},
                         {'activity'})

    def test_replay_follows_trace_clock(self):
        now = [0.0]

        def sleep(seconds):
            now[0] += seconds

        emit(load_signals(self.csv), lambda body: None, speed=10, clock=lambda: now[0], sleep=sleep)
        self.assertAlmostEqual(now[0], (400 - 1) / 10)  # first signal at 1 s, last at 400 s

    def test_receiver_rejects_truth_labels(self):
        body = {'seq': 0, 'session_id': 'a', 'kind': 'away', 'category': 'activity',
                'trace_time': 0, 'sent_at': 0, 'signal_truth': 'correct'}
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), method='POST')
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        error.exception.close()
        self.assertEqual(error.exception.code, 400)
        self.assertEqual(self.server.summary()['received'], 0)


if __name__ == '__main__':
    unittest.main()
