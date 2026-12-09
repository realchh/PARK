"""Mock PARK controller: receives emitted signals over HTTP, logs them and checks them.

POST /events takes one JSON signal; GET /summary returns counts, ordering and delivery delay.
"""
import argparse
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import time

REQUIRED = {'seq', 'session_id', 'kind', 'category', 'trace_time', 'sent_at'}
KINDS = {'typing', 'away', 'awaiting', 'agent_tool', 'closed'}
FORBIDDEN = {'signal_truth', 'truth'}


class Receiver(HTTPServer):
    def __init__(self, port, log_path=None):
        super().__init__(('127.0.0.1', port), Handler)
        self.records = []
        self.rejected = Counter()
        self.log = None
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self.log = open(log_path, 'w')

    def check(self, body):
        if not isinstance(body, dict):
            return 'not a JSON object'
        if REQUIRED - body.keys():
            return f'missing {sorted(REQUIRED - body.keys())}'
        if FORBIDDEN & body.keys():
            return 'truth label leaked to the controller'
        if body['kind'] not in KINDS:
            return f"unknown kind {body['kind']!r}"
        return None

    def summary(self):
        seqs = [r['seq'] for r in self.records]
        times = [r['trace_time'] for r in self.records]
        delays = sorted(r['received_at'] - r['sent_at'] for r in self.records)
        return {'received': len(self.records),
                'rejected': dict(self.rejected),
                'by_kind': dict(Counter(r['kind'] for r in self.records)),
                'sessions': len({r['session_id'] for r in self.records}),
                'duplicate_seq': len(seqs) - len(set(seqs)),
                'missing_seq': max(seqs) + 1 - len(set(seqs)) if seqs else 0,
                'out_of_order': sum(b < a for a, b in zip(times, times[1:])),
                'delivery_ms': {'median': round(1000 * delays[len(delays) // 2], 3),
                                'max': round(1000 * delays[-1], 3)} if delays else {}}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != '/events':
            return self.reply(404, {'error': 'unknown path'})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
        except ValueError:
            body = None
        problem = self.server.check(body)
        if problem:
            self.server.rejected[problem] += 1
            return self.reply(400, {'error': problem})
        body['received_at'] = time.time()
        self.server.records.append(body)
        if self.server.log:
            self.server.log.write(json.dumps(body) + '\n')
            self.server.log.flush()
        self.reply(200, {'ok': True})

    def do_GET(self):
        if self.path != '/summary':
            return self.reply(404, {'error': 'unknown path'})
        self.reply(200, self.server.summary())

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # keep the terminal quiet
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--log', type=Path, default=Path('results/emitter-mock/events.jsonl'))
    args = ap.parse_args()
    server = Receiver(args.port, args.log)
    print(f'listening on http://127.0.0.1:{server.server_port}/events (summary at /summary); Ctrl+C to stop')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    print(json.dumps(server.summary(), indent=2))


if __name__ == '__main__':
    main()
