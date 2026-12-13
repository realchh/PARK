"""Replay one trace window: signals to the controller and requests to vLLM, on one shared clock.

Both streams use the same sessions, window, trace origin (--start) and wall-clock start, so a
typing signal arrives before the request it warns about, as in the trace. Use --speed 1 for
results; higher speeds shorten warnings but not GPU work. Pick --start with busy_windows.py.

Writes <out>/requests.jsonl, <out>/signals.jsonl and <out>/summary.json (settings and results).
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import threading
import time

from emit_events import emit, http_sender, load_signals
from generate_requests import CAP, http_client, load_requests, run


def window(sessions, signals, start, hours):
    """Requests and signals with start <= trace_time < start + hours."""
    end = start + hours * 3600
    by_session = defaultdict(list)
    for rs in sessions.values():
        for q in rs:
            if start <= q.trace_time < end:
                by_session[q.session_id].append(q)
    return dict(by_session), [s for s in signals if start <= s.trace_time < end]


def replay(sessions, signals, send_signal, post_request, model, speed=1.0, delay_ms=0.0,
           cap=CAP, seed=0, t0=0.0, lead_s=1.0, request_log=None):
    """Start both streams lead_s seconds from now with trace time t0 at that instant."""
    start = time.monotonic() + lead_s
    out = {}

    def signals_thread():
        out['signals'] = emit(signals, send_signal, speed, delay_ms, t0=t0, start=start)

    thread = threading.Thread(target=signals_thread)
    thread.start()
    out['requests'] = run(sessions, post_request, model, speed, cap, seed, request_log, t0=t0, start=start)
    thread.join()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--events', type=Path, default=Path('data/events/events_q0.5_best_shrink1_n200.csv'))
    ap.add_argument('--signals-url', default='http://127.0.0.1:8765/events')
    ap.add_argument('--vllm-url', default='http://127.0.0.1:8000/v1/completions')
    ap.add_argument('--model', default='Qwen/Qwen2.5-Coder-7B')
    ap.add_argument('--start', type=float, required=True, help='window start, trace seconds')
    ap.add_argument('--hours', type=float, default=1.0, help='window length, trace hours')
    ap.add_argument('--speed', type=float, default=1.0, help='trace seconds per wall-clock second')
    ap.add_argument('--sessions', type=int, help='seeded random sample of N sessions')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cap', type=int, default=CAP, help='max prompt + output tokens per request')
    ap.add_argument('--keep-long', action='store_true', help='cap long sessions instead of dropping them')
    ap.add_argument('--delay-ms', type=float, default=0.0, help='fixed network delay per signal')
    ap.add_argument('--stream', action='store_true', help='Collect TTFT from streamed completion token IDs')
    ap.add_argument('--out', type=Path, required=True, help='new output directory')
    ap.add_argument('--dry-run', action='store_true', help='print what would be sent, without sending')
    args = ap.parse_args()

    drop_over = None if args.keep_long else args.cap
    sessions, dropped = load_requests(args.events, args.sessions, args.seed, drop_over)
    signals = load_signals(args.events, args.sessions, args.seed, drop_over)
    sessions, signals = window(sessions, signals, args.start, args.hours)
    requests = sum(len(rs) for rs in sessions.values())
    print(f'window {args.start:.0f} s + {args.hours:g} h: {requests} requests from {len(sessions)} sessions, '
          f'{len(signals)} signals ({len(dropped)} sessions over {args.cap} tokens dropped); '
          f'about {args.hours * 60 / args.speed:.1f} min at {args.speed:g}x')
    if args.dry_run:
        return
    if args.out.exists():
        raise SystemExit(f'{args.out} already exists; choose a new --out so earlier results are kept')
    args.out.mkdir(parents=True)
    with (args.out / 'requests.jsonl').open('w') as request_log, \
            (args.out / 'signals.jsonl').open('w') as signal_log:
        send = http_sender(args.signals_url)

        def send_signal(body):
            send(body)
            signal_log.write(json.dumps(body) + '\n')
            signal_log.flush()

        result = replay(sessions, signals, send_signal, http_client(args.vllm_url, stream=args.stream), args.model,
                        args.speed, args.delay_ms, args.cap, args.seed, t0=args.start,
                        request_log=request_log)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    summary = {'settings': settings, 'dropped_sessions': len(dropped), **result}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
