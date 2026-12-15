import csv
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from emit_events import Signal, load_signals
from busy_windows import busy_windows
from generate_requests import History, http_client, load_requests, read_completion_stream, run
from run_replay import load_withdrawals, replay, window
from mock_vllm import MockVLLM

COLUMNS = ['time', 'kind', 'sid', 'round_index', 'input_tokens', 'output_tokens',
           'provider_cached_tokens', 'shrinks_to']
ROWS = [
    (0.0, 'request', 'a', 0, 100, 20, 0, ''),
    (1.0, 'agent_tool', 'a', '', '', '', '', ''),
    (2.0, 'request', 'a', 1, 150, 10, 112, ''),  # previous 120 tokens + 30 new
    (9.0, 'request', 'a', 2, 50, 5, 40, 50),     # shrink: keep 40 cached tokens, add 10
    (3.0, 'request', 'b', 0, 64, 0, 0, ''),
    (4.0, 'request', 'c', 0, 200, 10, 0, ''),    # over a 180-token cap
    (5.0, 'request', 'c', 1, 300, 10, 200, ''),
    (6.0, 'awaiting', 'c', '', '', '', '', ''),
]


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.csv = Path(self.tmp.name) / 'events.csv'
        with self.csv.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            w.writerows(ROWS)
        self.server = MockVLLM(0, max_context=180)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f'http://127.0.0.1:{self.server.server_port}/v1/completions'

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def test_history_reuses_prefix_and_cuts_on_shrink(self):
        history = History('a')
        r0, r1, r2 = load_requests(self.csv)[0]['a']
        p0 = history.prompt(r0)
        out0 = history.fresh(20)
        history.add_output(out0)
        p1 = history.prompt(r1)
        history.add_output(history.fresh(10))
        p2 = history.prompt(r2)
        self.assertEqual([len(p0), len(p1), len(p2)], [100, 150, 50])
        self.assertEqual(p1[:120], p0 + out0)
        self.assertEqual(p2[:40], p1[:40])
        self.assertNotEqual(p2[40:], p1[40:50])
        self.assertNotEqual(History('b').fresh(16), History('a').fresh(16))

    def test_cap_stops_growth_and_keeps_prefix(self):
        history = History('c')
        r0, r1 = load_requests(self.csv)[0]['c']
        p0 = history.prompt(r0, cap=180)
        history.add_output(history.fresh(10))
        p1 = history.prompt(r1, cap=180)
        self.assertEqual([len(p0), len(p1)], [170, 170])  # 180 minus 10 output tokens
        self.assertEqual(p1, p0)

    def test_drops_sessions_over_cap(self):
        sessions, dropped = load_requests(self.csv, drop_over=180)
        self.assertEqual(dropped, ['c'])
        self.assertEqual(sorted(sessions), ['a', 'b'])
        result = run(sessions, http_client(self.url), 'test-model', speed=1e6, cap=180)
        self.assertEqual((result['sent'], result['errors'], result['capped_requests']), (4, 0, 0))

    def test_withdrawals_stay_in_gaps_and_do_not_overlap(self):
        requests, _ = load_requests(self.csv)
        signals = load_signals(self.csv)
        manifest = self.csv.with_suffix('.json')
        manifest.write_text(json.dumps([{'session_id': 'a', 'typing_at': 3, 'away_at': 6}]))
        self.assertEqual([(hint.kind, hint.trace_time) for hint in load_withdrawals(manifest, requests, signals, 0, 10)],
                         [('typing', 3), ('away', 6)])
        for extra, error in (({'typing_at': 4, 'away_at': 5}, 'overlaps'),
                             ({'typing_at': 8, 'away_at': 9}, 'before another')):
            with self.subTest(extra=extra):
                manifest.write_text(json.dumps([{'session_id': 'a', 'typing_at': 3, 'away_at': 6},
                                                {'session_id': 'a', **extra}]))
                with self.assertRaisesRegex(ValueError, error):
                    load_withdrawals(manifest, requests, signals, 0, 10)

    def test_interleaved_withdrawal_uses_source_time_for_sequence(self):
        sent = []
        signals = [Signal(1, 'a', 'awaiting'), Signal(4, 'a', 'typing'),
                   Signal(2, 'a', 'typing'), Signal(3, 'a', 'away')]
        replay({}, signals, sent.append, None, 'test-model', speed=1e6, lead_s=0)
        self.assertEqual([(row['seq'], row['kind'], row['trace_time']) for row in sent],
                         [(0, 'awaiting', 1), (1, 'typing', 2), (2, 'away', 3), (3, 'typing', 4)])

    def test_emitter_drops_and_samples_the_same_sessions(self):
        self.assertEqual({s.session_id for s in load_signals(self.csv, drop_over=180)}, {'a'})
        self.assertEqual({s.session_id for s in load_signals(self.csv)}, {'a', 'c'})
        for seed in range(5):
            requests, _ = load_requests(self.csv, sessions=1, seed=seed)
            signals = load_signals(self.csv, sessions=1, seed=seed)
            self.assertTrue({s.session_id for s in signals} <= set(requests))

    def test_keep_long_caps_and_mock_sees_cache_reuse(self):
        log = io.StringIO()
        sessions, _ = load_requests(self.csv)
        result = run(sessions, http_client(self.url), 'test-model', speed=1e6, cap=180, log=log)
        self.assertEqual((result['sent'], result['errors'], result['output_mismatch']), (6, 0, 0))
        self.assertEqual((result['capped_requests'], result['capped_sessions']), (2, 1))
        self.assertEqual(self.server.summary()['rejected'], {})
        records = [json.loads(line) for line in log.getvalue().splitlines()]
        cached = {(r['session_id'], r['round_index']): r['cached_tokens'] for r in records}
        # round 1 reuses 7 full blocks of round 0's 120 tokens; the shrink keeps 2 full blocks of 40
        self.assertEqual([cached['a', i] for i in range(3)], [0, 112, 32])
        self.assertEqual(cached['b', 0], 0)
        self.assertEqual([cached['c', 0], cached['c', 1]], [0, 160])  # capped round reuses 10 blocks

    def test_busy_windows_rank_by_sessions_sending(self):
        sessions, _ = load_requests(self.csv)
        best = busy_windows(sessions, hours=4 / 3600, step_min=1 / 60, top=2)
        self.assertEqual([(w['start'], w['sessions_sending'], w['requests']) for w in best],
                         [(2.0, 3, 4), (6.0, 1, 1)])  # a, b, c at 2-5 s; then 6-10 s holds the 9 s request

    def test_streaming_replay_records_ttft_and_preserves_generated_tokens(self):
        sessions, _ = load_requests(self.csv, drop_over=180)
        log = io.StringIO()
        result = run(sessions, http_client(self.url, stream=True),
                     'test-model', speed=1e6, cap=180, log=log)
        self.assertEqual((result['sent'], result['errors'], result['output_mismatch']), (4, 0, 0))
        self.assertEqual(result['ttft_samples'], 4)
        self.assertLessEqual(result['ttft_p50_ms'], result['ttft_p95_ms'])
        records = [json.loads(line) for line in log.getvalue().splitlines()]
        rounds = {r['round_index']: r for r in records if r['session_id'] == 'a'}
        self.assertEqual([rounds[i]['cached_tokens'] for i in range(3)], [0, 112, 32])
        for row in records:
            self.assertEqual(row['returned_token_ids'], row['output_tokens'])
            self.assertLessEqual(row['ttft_ms'], row['latency_ms'])

    def test_stream_rejects_missing_tokens_and_truncated_response(self):
        usage = b'data: {"usage":{"completion_tokens": 1}}\n'
        token = b'data: {"choices":[{"token_ids":[123]}]}\n'
        with self.assertRaisesRegex(ValueError, 'token IDs matching final usage'):
            read_completion_stream([usage, b'data: [DONE]\n'], time.monotonic())
        with self.assertRaisesRegex(ValueError, 'before \\[DONE\\]'):
            read_completion_stream([token, usage], time.monotonic())

    def test_replay_shares_one_clock(self):
        sessions, _ = load_requests(self.csv, drop_over=180)
        signals = load_signals(self.csv, drop_over=180)
        sessions, signals = window(sessions, signals, 0.0, 1.0)
        sent = []
        before = time.monotonic()
        result = replay(sessions, signals, lambda body: sent.append(time.monotonic()),
                        http_client(self.url), 'test-model', speed=10, t0=0.0, lead_s=0.2)
        self.assertEqual((result['requests']['sent'], result['signals']['sent']), (4, 1))
        # the agent_tool signal at trace 1.0 s goes out 0.1 s after the shared start, not at once
        self.assertAlmostEqual(sent[0] - before, 0.3, delta=0.05)

    def test_mock_rejects_unpinned_output_length(self):
        payload = {'prompt': [1, 2, 3], 'max_tokens': 5}
        request = urllib.request.Request(self.url, data=json.dumps(payload).encode(), method='POST')
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        error.exception.close()
        self.assertEqual(error.exception.code, 400)
        self.assertEqual(self.server.summary()['requests'], 0)


if __name__ == '__main__':
    unittest.main()
