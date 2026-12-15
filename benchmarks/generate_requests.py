"""Replay the dataset's LLM requests to a vLLM server with session-consistent synthetic tokens.

Each session keeps a token history. A request reuses that history (cut back to the cached
prefix on a shrink), adds fresh tokens up to input_tokens, and asks for exactly output_tokens.
The generated tokens are appended to the history, so the next round shares the whole prefix.

Sessions that ever need more than the model's context (--cap) are dropped, as in the logical
replay, so every request sent has its true size. With --keep-long they are kept and capped
instead: prompt + output never exceed --cap, so a session that reaches the cap stops growing
and keeps reusing its first tokens.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import threading
import time
import urllib.error
import urllib.request

from audit_events import event_rows
from characterize import quantile

VOCAB = (1000, 150000)  # ordinary Qwen2.5 token IDs, below its special tokens (151643+)
CAP = 130816  # longest context measured for Qwen2.5-Coder-7B (YaRN) on the A6000


@dataclass(frozen=True)
class Request:
    trace_time: float
    session_id: str
    round_index: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int  # provider_cached_tokens; only used to place the cut on a shrink
    shrink: bool


def count(value):
    return int(float(value)) if value else 0


def load_requests(path, sessions=None, seed=0, drop_over=None):
    """Request rows grouped by session in round order, plus the sessions dropped because a
    request needs more than drop_over tokens. Sampling picks from the sessions that remain."""
    by_session = defaultdict(list)
    with event_rows(Path(path)) as reader:
        for r in reader:
            if r['kind'] != 'request':
                continue
            sid = r['sid']
            by_session[sid].append(Request(
                float(r['time']), sid,
                count(r['round_index']) if r.get('round_index') else len(by_session[sid]),
                count(r['input_tokens']), count(r['output_tokens']),
                count(r.get('provider_cached_tokens')), bool(r.get('shrinks_to'))))
    dropped = []
    if drop_over:
        dropped = sorted(s for s, rs in by_session.items() if any(capped(q, drop_over) for q in rs))
        for s in dropped:
            del by_session[s]
    if sessions:
        keep = random.Random(seed).sample(sorted(by_session), min(sessions, len(by_session)))
        by_session = {s: by_session[s] for s in keep}
    return {s: sorted(rs, key=lambda q: q.round_index) for s, rs in by_session.items()}, dropped


def output_len(request, cap=CAP):
    return min(max(request.output_tokens, 1), cap - 1)  # vLLM needs at least one output token


def capped(request, cap=CAP):
    return request.input_tokens + output_len(request, cap) > cap


class History:
    """Token IDs one session has sent and received so far."""

    def __init__(self, session_id, seed=0):
        self.rng = random.Random(hashlib.sha256(f'{seed}:{session_id}'.encode()).digest())
        self.tokens = []

    def fresh(self, n):
        return [self.rng.randrange(*VOCAB) for _ in range(n)]

    def prompt(self, request, cap=CAP):
        target = min(request.input_tokens, cap - output_len(request, cap))
        keep = min(request.cached_tokens, target) if request.shrink else target
        self.tokens = self.tokens[:keep]
        self.tokens += self.fresh(target - len(self.tokens))
        return list(self.tokens)

    def add_output(self, token_ids):
        self.tokens += token_ids


def body(request, prompt, model, cap=CAP):
    n = output_len(request, cap)
    return {'model': model, 'prompt': prompt, 'max_tokens': n, 'min_tokens': n,
            'ignore_eos': True, 'temperature': 0.0, 'return_token_ids': True,
            'user': request.session_id}


def read_completion_stream(response, started):
    """Read vLLM's completion deltas, keeping the original generated token IDs."""
    token_ids = []
    ttft_ms = None
    usage = None
    for line in response:
        if not line.startswith(b'data:'):
            continue
        received = time.monotonic()
        data = line[5:].strip()
        if data == b'[DONE]':
            break
        chunk = json.loads(data)
        if 'error' in chunk:
            raise ValueError(f"vLLM stream error: {chunk['error']}")
        for choice in chunk.get('choices', ()):
            ids = choice.get('token_ids') or []
            if ids:
                if ttft_ms is None:
                    ttft_ms = (received - started) * 1000
                token_ids.extend(ids)
        if chunk.get('usage') is not None:
            usage = chunk['usage']
    else:
        raise ValueError('Completion stream ended before [DONE].')
    if ttft_ms is None or usage is None or usage.get('completion_tokens') != len(token_ids):
        raise ValueError('Completion stream must include token IDs matching final usage.')
    return {'choices': [{'token_ids': token_ids}], 'usage': usage,
            'ttft_ms': ttft_ms, 'latency_ms': (time.monotonic() - started) * 1000}


def http_client(url, timeout=600, *, stream=False):
    def post(payload):
        if stream:
            payload = dict(payload, stream=True, stream_options={'include_usage': True})
        request = urllib.request.Request(url, data=json.dumps(payload).encode(), method='POST',
                                         headers={'Content-Type': 'application/json'})
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                reply = read_completion_stream(response, started) if stream else json.load(response)
        except urllib.error.HTTPError as exc:
            if not stream:
                raise
            with exc:
                raise ValueError(f'HTTP {exc.code}: {exc.read().decode(errors="replace")}') from exc
        if stream and reply['usage'].get('prompt_tokens') != len(payload['prompt']):
            raise ValueError(f"Unexpected prompt length in usage: {reply['usage']}")
        return reply
    return post


def run(sessions, post, model, speed=60.0, cap=CAP, seed=0, log=None, t0=None, start=None):
    """One thread per session. Each request goes out at its trace time divided by speed,
    or as soon as the session's previous request finishes if that is later. t0 and start
    (time.monotonic) default to the first request and now; the launcher shares them."""
    if not sessions:
        return {'sent': 0}
    if t0 is None:
        t0 = min(q.trace_time for rs in sessions.values() for q in rs)
    if start is None:
        start = time.monotonic()
    records, lock = [], threading.Lock()

    def replay(requests):
        history = History(requests[0].session_id, seed)
        for q in requests:
            due = (q.trace_time - t0) / speed
            wait = due - (time.monotonic() - start)
            if wait > 0:
                time.sleep(wait)
            prompt = history.prompt(q, cap)
            prompt_hash = hashlib.sha256(json.dumps(prompt, separators=(',', ':')).encode()).hexdigest()
            sent = time.monotonic()
            record = {'session_id': q.session_id, 'round_index': q.round_index,
                      'trace_time': q.trace_time, 'sent_at': time.time(),
                      'late_ms': round(1000 * max(0.0, sent - start - due), 3),
                      'trace_input_tokens': q.input_tokens, 'prompt_tokens': len(prompt),
                      'max_tokens': output_len(q, cap), 'capped': capped(q, cap), 'prompt_sha256': prompt_hash}
            try:
                reply = post(body(q, prompt, model, cap))
            except Exception as error:  # keep the session going so later lengths stay right
                record['error'] = str(error)
                output = history.fresh(q.output_tokens)
            else:
                usage = reply.get('usage') or {}
                ids = reply['choices'][0].get('token_ids') or []
                output = ids or history.fresh(q.output_tokens)
                record.update(output_tokens=usage.get('completion_tokens'),
                              returned_token_ids=len(ids),
                              cached_tokens=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
                              latency_ms=round(reply.get('latency_ms', 1000 * (time.monotonic() - sent)), 3))
                if 'ttft_ms' in reply:
                    record['ttft_ms'] = round(reply['ttft_ms'], 3)
            history.add_output(output[:q.output_tokens])
            with lock:
                records.append(record)
                if log:
                    log.write(json.dumps(record) + '\n')
                    log.flush()

    threads = [threading.Thread(target=replay, args=(rs,)) for rs in sessions.values()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ok = [r for r in records if 'error' not in r]
    cached = [r['cached_tokens'] for r in ok if r.get('cached_tokens') is not None]
    result = {'sent': len(records), 'errors': len(records) - len(ok), 'sessions': len(sessions),
            'capped_requests': sum(r['capped'] for r in records),
            'capped_sessions': len({r['session_id'] for r in records if r['capped']}),
            'prompt_tokens': sum(r['prompt_tokens'] for r in records),
            'cached_tokens': sum(cached) if cached else None,
            'output_mismatch': sum(r['output_tokens'] != r['max_tokens'] for r in ok),
            'max_late_ms': max(r['late_ms'] for r in records),
            'wall_s': round(time.monotonic() - start, 3)}
    ttft = [r['ttft_ms'] for r in ok if 'ttft_ms' in r]
    if ttft:
        result.update(ttft_samples=len(ttft), ttft_p50_ms=round(quantile(ttft, .5), 3),
                      ttft_p95_ms=round(quantile(ttft, .95), 3))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--events', type=Path, default=Path('data/events/events_q0.5_best_shrink1_n200.csv'))
    ap.add_argument('--url', default='http://127.0.0.1:8000/v1/completions')
    ap.add_argument('--model', default='Qwen/Qwen2.5-Coder-7B')
    ap.add_argument('--speed', type=float, default=60.0, help='trace seconds per wall-clock second')
    ap.add_argument('--sessions', type=int, help='seeded random sample of N sessions')
    ap.add_argument('--start', type=float, help='window start, trace seconds (default: first request)')
    ap.add_argument('--hours', type=float, help='only replay this many trace hours from --start')
    ap.add_argument('--limit', type=int, help='send only the first N requests')
    ap.add_argument('--cap', type=int, default=CAP, help='max prompt + output tokens per request')
    ap.add_argument('--keep-long', action='store_true',
                    help='cap sessions longer than --cap instead of dropping them')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--stream', action='store_true', help='Collect TTFT from streamed completion token IDs')
    ap.add_argument('--log', type=Path, default=Path('results/request-generator/requests.jsonl'))
    ap.add_argument('--dry-run', action='store_true', help='print request sizes instead of sending')
    args = ap.parse_args()

    sessions, dropped = load_requests(args.events, args.sessions, args.seed,
                                      None if args.keep_long else args.cap)
    requests = sorted((q for rs in sessions.values() for q in rs), key=lambda q: q.trace_time)
    if args.hours and requests:
        start = requests[0].trace_time if args.start is None else args.start
        requests = [q for q in requests if start <= q.trace_time < start + args.hours * 3600]
    requests = requests[:args.limit]
    sessions = defaultdict(list)
    for q in requests:
        sessions[q.session_id].append(q)
    sessions = {s: sorted(rs, key=lambda q: q.round_index) for s, rs in sessions.items()}
    span = requests[-1].trace_time - requests[0].trace_time if requests else 0
    over = sum(capped(q, args.cap) for q in requests)
    print(f'{len(requests)} requests from {len(sessions)} sessions; {len(dropped)} sessions over {args.cap} '
          f'tokens dropped, {over} requests capped; '
          f'trace span {span / 3600:.1f} h, about {span / args.speed / 60:.1f} min at {args.speed:g}x')
    if args.dry_run:
        for s, rs in sessions.items():
            history = History(s, args.seed)
            for q in rs:
                prompt = history.prompt(q, args.cap)
                print(json.dumps({'session_id': s, 'round_index': q.round_index, 'trace_time': q.trace_time,
                                  'trace_input_tokens': q.input_tokens, 'prompt_tokens': len(prompt),
                                  'max_tokens': output_len(q, args.cap), 'shrink': q.shrink}))
                history.add_output(history.fresh(q.output_tokens))
        return
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open('w') as log:
        result = run(sessions, http_client(args.url, stream=args.stream),
                     args.model, args.speed, args.cap, args.seed, log)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
