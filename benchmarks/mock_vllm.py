"""Mock vLLM server: answers /v1/completions from the request generator and checks each request.

It imitates vLLM's automatic prefix caching on 16-token blocks, so cached_tokens shows how much
of a prompt repeats tokens the server has already seen. It never evicts, so its hit counts are
an upper bound. GET /summary returns totals.
"""
import argparse
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import random

BLOCK = 16


class MockVLLM(HTTPServer):
    def __init__(self, port, max_context=None, log_path=None):
        super().__init__(('127.0.0.1', port), Handler)
        self.max_context = max_context
        self.blocks = set()
        self.rng = random.Random(0)
        self.records = []
        self.rejected = Counter()
        self.log = None
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self.log = open(log_path, 'w')

    def check(self, body):
        if not isinstance(body, dict):
            return 'not a JSON object'
        prompt, n = body.get('prompt'), body.get('max_tokens')
        if not isinstance(prompt, list) or not prompt or not all(isinstance(t, int) for t in prompt):
            return 'prompt must be a non-empty list of token IDs'
        if not isinstance(n, int) or n < 1:
            return 'max_tokens must be a positive integer'
        if body.get('min_tokens') != n or body.get('ignore_eos') is not True:
            return 'output length not pinned (min_tokens = max_tokens, ignore_eos)'
        if self.max_context and len(prompt) + n > self.max_context:
            return 'longer than max context'
        return None

    def block_hashes(self, tokens):
        h = None
        for i in range(0, len(tokens) - BLOCK + 1, BLOCK):
            h = hash((h, tuple(tokens[i:i + BLOCK])))
            yield h

    def cached(self, prompt):
        """Longest block-aligned prefix already seen; like vLLM, the last prompt token is always computed."""
        hit = 0
        for h in self.block_hashes(prompt[:-1]):
            if h not in self.blocks:
                break
            hit += BLOCK
        return hit

    def complete(self, body):
        prompt, n = body['prompt'], body['max_tokens']
        hit = self.cached(prompt)
        output = [self.rng.randrange(1000, 150000) for _ in range(n)]
        self.blocks.update(self.block_hashes(prompt + output))
        record = {'session_id': body.get('user'), 'prompt_tokens': len(prompt),
                  'cached_tokens': hit, 'completion_tokens': n}
        self.records.append(record)
        if self.log:
            self.log.write(json.dumps(record) + '\n')
            self.log.flush()
        return {'id': f'cmpl-{len(self.records)}', 'object': 'text_completion', 'model': body.get('model'),
                'choices': [{'index': 0, 'text': '', 'token_ids': output, 'finish_reason': 'length'}],
                'usage': {'prompt_tokens': len(prompt), 'completion_tokens': n,
                          'total_tokens': len(prompt) + n, 'prompt_tokens_details': {'cached_tokens': hit}}}

    def summary(self):
        prompt = sum(r['prompt_tokens'] for r in self.records)
        cached = sum(r['cached_tokens'] for r in self.records)
        return {'requests': len(self.records), 'rejected': dict(self.rejected),
                'sessions': len({r['session_id'] for r in self.records}),
                'prompt_tokens': prompt, 'cached_tokens': cached,
                'hit_rate': round(cached / prompt, 4) if prompt else None}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != '/v1/completions':
            return self.reply(404, {'error': 'unknown path'})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
        except ValueError:
            body = None
        problem = self.server.check(body)
        if problem:
            self.server.rejected[problem] += 1
            return self.reply(400, {'error': problem})
        completion = self.server.complete(body)
        if body.get('stream'):
            self.reply_stream(completion, body.get('stream_options') or {})
        else:
            self.reply(200, completion)

    def reply_stream(self, completion, options):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        choice = completion['choices'][0]
        tokens = choice['token_ids']
        for ids in ([], tokens[:1], tokens[1:]):
            chunk = {'choices': [{'index': 0, 'text': '', 'token_ids': ids}]}
            self.wfile.write(b'data: ' + json.dumps(chunk).encode() + b'\n\n')
        if options.get('include_usage'):
            chunk = {'choices': [], 'usage': completion['usage']}
            self.wfile.write(b'data: ' + json.dumps(chunk).encode() + b'\n\n')
        self.wfile.write(b'data: [DONE]\n\n')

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
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--max-context', type=int, default=130816)
    ap.add_argument('--log', type=Path, default=Path('results/request-generator/mock_vllm.jsonl'))
    args = ap.parse_args()
    server = MockVLLM(args.port, args.max_context, args.log)
    print(f'listening on http://127.0.0.1:{server.server_port}/v1/completions (summary at /summary)')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    print(json.dumps(server.summary(), indent=2))


if __name__ == '__main__':
    main()
