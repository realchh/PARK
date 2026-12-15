"""Replay one trace window: signals to the controller and requests to vLLM, on one shared clock.

Both streams use the same sessions, window, trace origin (--start) and wall-clock start, so a
typing signal arrives before the request it warns about, as in the trace. Use --speed 1 for
results; higher speeds shorten warnings but not GPU work. Pick --start with busy_windows.py.

Writes <out>/requests.jsonl, <out>/signals.jsonl and <out>/summary.json (settings and results).
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import threading
import time

from emit_events import Signal, emit, http_sender, load_signals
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


def load_withdrawals(path, sessions, signals, start, end):
    """Load synthetic typing/away pairs in gaps of the unmodified trace."""
    placements = defaultdict(set)
    for signal in signals:
        placements[signal.session_id].add(signal.trace_time)
    synthetic = []
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError('Expected a nonempty list of withdrawal pairs.')
    previous_away = {}
    for row in sorted(rows, key=lambda row: row['typing_at']):
        sid, typing, away = row['session_id'], row['typing_at'], row['away_at']
        if (sid not in sessions or not math.isfinite(typing) or not math.isfinite(away)
                or not start <= typing < away < end):
            raise ValueError(f'Withdrawal must be inside the window for a replayed session: {row}')
        times = [request.trace_time for request in sessions[sid]]
        if not any(t < typing for t in times) or any(typing <= t <= away for t in times):
            raise ValueError(f'Withdrawal must follow a request and finish before another: {row}')
        if typing <= previous_away.get(sid, -math.inf) or any(typing <= t <= away for t in placements[sid]):
            raise ValueError(f'Withdrawal overlaps another signal: {row}')
        previous_away[sid] = away
        synthetic.extend((Signal(typing, sid, 'typing'), Signal(away, sid, 'away')))
    return synthetic


def replay(sessions, signals, send_signal, post_request, model, speed=1.0, delay_ms=0.0,
           cap=CAP, seed=0, t0=0.0, lead_s=1.0, request_log=None):
    """Start both streams lead_s seconds from now with trace time t0 at that instant."""
    start = time.monotonic() + lead_s
    out = {}
    signal_errors = []

    def signals_thread():
        try:
            ordered = sorted(signals, key=lambda signal: signal.trace_time)
            out['signals'] = emit(ordered, send_signal, speed, delay_ms, t0=t0, start=start)
        except Exception as exc:
            signal_errors.append(exc)

    thread = threading.Thread(target=signals_thread)
    thread.start()
    try:
        out['requests'] = run(sessions, post_request, model, speed, cap, seed, request_log, t0=t0, start=start)
    finally:
        thread.join()
    if signal_errors:
        raise signal_errors[0]
    return out


def observe_replay(run_replay, status_url, metrics_url, output):
    from verify_live_prefetch import counters, request_json

    stop = threading.Event()
    errors = []
    samples = []
    initial_counters = counters(metrics_url)
    initial_stats = request_json(status_url)['stats']

    def sample():
        try:
            with output.open('w', buffering=1) as log:
                while not stop.is_set():
                    status = request_json(status_url)
                    value = status.get('gpu_cache_held_bytes')
                    if value is not None:
                        samples.append((time.monotonic(), value))
                        log.write(json.dumps({'time': samples[-1][0], 'gpu_cache_held_bytes': value}) + '\n')
                    stop.wait(.25)
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=sample)
    worker.start()
    try:
        result = run_replay()
    finally:
        stop.set()
        worker.join()
    if errors:
        raise errors[0]
    final_status = request_json(status_url)
    end = counters(metrics_url)
    if len(samples) < 2:
        raise RuntimeError('Too few engine cache observations to integrate GPU occupancy.')
    byte_seconds = sum(v * (t2 - t) for (t, v), (t2, _) in zip(samples, samples[1:]))
    result['engine'] = {
        'metric_delta': {key: end[key] - initial_counters[key] for key in end},
        'controller_stats_delta': {key: v - initial_stats.get(key, 0) for key, v in final_status['stats'].items()},
        'pending_actions_at_end': final_status.get('pending_actions'),
        'mean_observed_gpu_cache_bytes': byte_seconds / (samples[-1][0] - samples[0][0]),
        'observed_gpu_cache_byte_seconds': byte_seconds,
        'peak_observed_gpu_cache_bytes': max(v for _, v in samples),
        'occupancy_samples': len(samples),
    }
    return result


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
    ap.add_argument('--no-signals', action='store_true', help='Replay the same workload without editor events')
    typing_mode = ap.add_mutually_exclusive_group()
    typing_mode.add_argument('--no-typing', action='store_true', help='Omit typing while keeping other trace signals')
    typing_mode.add_argument('--synthetic-withdrawals', type=Path, help='JSON list of session_id, typing_at, and away_at pairs')
    ap.add_argument('--status-url')
    ap.add_argument('--metrics-url')
    ap.add_argument('--out', type=Path, required=True, help='new output directory')
    ap.add_argument('--dry-run', action='store_true', help='print what would be sent, without sending')
    args = ap.parse_args()
    if bool(args.status_url) != bool(args.metrics_url):
        ap.error('Supply both --status-url and --metrics-url to collect engine observations.')
    if args.no_signals and (args.no_typing or args.synthetic_withdrawals):
        ap.error('--no-signals cannot be combined with typing ablations.')

    drop_over = None if args.keep_long else args.cap
    sessions, dropped = load_requests(args.events, args.sessions, args.seed, drop_over)
    signals = load_signals(args.events, args.sessions, args.seed, drop_over)
    sessions, signals = window(sessions, signals, args.start, args.hours)
    if args.no_signals:
        signals = []
    elif args.no_typing:
        signals = [signal for signal in signals if signal.kind != 'typing']
    synthetic = []
    if args.synthetic_withdrawals:
        try:
            synthetic = load_withdrawals(args.synthetic_withdrawals, sessions, signals,
                                          args.start, args.start + args.hours * 3600)
        except (ValueError, OSError, TypeError, KeyError) as exc:
            ap.error(f'Invalid synthetic withdrawal manifest: {exc}')
        signals += synthetic
    synthetic_keys = {(signal.session_id, signal.trace_time, signal.kind) for signal in synthetic}
    requests = sum(len(rs) for rs in sessions.values())
    print(f'window {args.start:.0f} s + {args.hours:g} h: {requests} requests from {len(sessions)} sessions, '
          f'{len(signals)} signals ({len(dropped)} sessions over {args.cap} tokens dropped); '
          f'about {args.hours * 60 / args.speed:.1f} min at {args.speed:g}x')
    if args.dry_run:
        return
    if not requests:
        ap.error('No requests in the selected trace window.')
    if args.out.exists():
        raise SystemExit(f'{args.out} already exists; choose a new --out so earlier results are kept')
    args.out.mkdir(parents=True)
    with (args.out / 'requests.jsonl').open('w') as request_log, \
            (args.out / 'signals.jsonl').open('w') as signal_log:
        send = http_sender(args.signals_url)

        def send_signal(body):
            send(body)
            if (body['session_id'], body['trace_time'], body['kind']) in synthetic_keys:
                body = {**body, 'synthetic': True}
            signal_log.write(json.dumps(body) + '\n')
            signal_log.flush()

        def run_trace():
            return replay(sessions, signals, send_signal,
                          http_client(args.vllm_url, stream=args.stream), args.model,
                          args.speed, args.delay_ms, args.cap, args.seed, t0=args.start,
                          request_log=request_log)

        result = (observe_replay(run_trace, args.status_url, args.metrics_url, args.out / 'occupancy.jsonl')
                  if args.status_url else run_trace())
    with (args.out / 'requests.jsonl').open() as log:
        result['requests']['schedule_late_over_50ms'] = sum(json.loads(line)['late_ms'] > 50 for line in log)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    summary = {'settings': settings, 'dropped_sessions': len(dropped), **result}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
