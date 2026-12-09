"""Replay activity and lifecycle signals from the dataset event trace to a PARK controller.

Activity events (typing, away)
Lifecycle events (awaiting, agent_tool, closed)

Sessions are chosen exactly as in generate_requests.py (same --sessions, --seed, --cap and
--keep-long), so the controller only hears about sessions that also send requests.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
import urllib.request

from audit_events import event_rows
from generate_requests import CAP, load_requests

CATEGORY = {'typing': 'activity', 'away': 'activity',
            'awaiting': 'lifecycle', 'agent_tool': 'lifecycle', 'closed': 'lifecycle'}


@dataclass(frozen=True)
class Signal:
    trace_time: float
    session_id: str
    kind: str


def load_signals(path, sessions=None, seed=0, drop_over=None):
    keep = set(load_requests(path, sessions, seed, drop_over)[0]) if sessions or drop_over else None
    with event_rows(Path(path)) as reader:
        rows = [Signal(float(r['time']), r['sid'], r['kind']) for r in reader
                if r['kind'] in CATEGORY and (keep is None or r['sid'] in keep)]
    return sorted(rows, key=lambda s: s.trace_time)


def message(seq, signal):
    return {'seq': seq, 'session_id': signal.session_id, 'kind': signal.kind,
            'category': CATEGORY[signal.kind], 'trace_time': signal.trace_time}


def http_sender(url, timeout=5):
    def send(body):
        request = urllib.request.Request(url, data=json.dumps(body).encode(), method='POST',
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
    return send


def network_delay_s(signal, delay_ms):
    """Hook for the network-latency model; currently the same fixed delay for every signal."""
    return delay_ms / 1000


def emit(signals, send, speed=60.0, delay_ms=0.0, clock=time.monotonic, sleep=time.sleep,
         t0=None, start=None):
    """Send each signal when its trace time (divided by speed) plus network delay comes due.
    t0 (trace seconds) and start (clock value) default to the first signal and now; the launcher
    passes shared values so signals and requests stay on one clock."""
    if not signals:
        return {'sent': 0}
    t0 = signals[0].trace_time if t0 is None else t0
    plan = sorted(((s.trace_time - t0) / speed + network_delay_s(s, delay_ms), seq, s)
                  for seq, s in enumerate(signals))
    start = clock() if start is None else start
    late, errors = [], []
    for due, seq, signal in plan:
        wait = due - (clock() - start)
        if wait > 0:
            sleep(wait)
        late.append(max(0.0, clock() - start - due))
        body = message(seq, signal)
        body['sent_at'] = time.time()
        try:
            send(body)
        except Exception as error:  # keep the replay on schedule; report failures at the end
            errors.append(str(error))
    return {'sent': len(plan), 'errors': len(errors), 'first_error': errors[0] if errors else None,
            'max_late_ms': round(1000 * max(late), 3), 'wall_s': round(clock() - start, 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--events', type=Path, default=Path('data/events/events_q0.5_best_shrink1_n200.csv'))
    ap.add_argument('--url', default='http://127.0.0.1:8765/events')
    ap.add_argument('--speed', type=float, default=60.0, help='trace seconds per wall-clock second')
    ap.add_argument('--sessions', type=int, help='seeded random sample of N sessions')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cap', type=int, default=CAP, help='drop sessions needing more tokens than this')
    ap.add_argument('--keep-long', action='store_true', help='keep sessions longer than --cap')
    ap.add_argument('--start', type=float, help='window start, trace seconds (default: first signal)')
    ap.add_argument('--hours', type=float, help='only replay this many trace hours from --start')
    ap.add_argument('--limit', type=int, help='send only the first N signals')
    ap.add_argument('--delay-ms', type=float, default=0.0, help='fixed network delay per signal')
    ap.add_argument('--dry-run', action='store_true', help='print signals instead of sending, without waiting')
    args = ap.parse_args()

    signals = load_signals(args.events, args.sessions, args.seed, None if args.keep_long else args.cap)
    if args.hours and signals:
        start = signals[0].trace_time if args.start is None else args.start
        signals = [s for s in signals if start <= s.trace_time < start + args.hours * 3600]
    signals = signals[:args.limit]
    span = signals[-1].trace_time - signals[0].trace_time if signals else 0
    print(f'{len(signals)} signals from {len({s.session_id for s in signals})} sessions; trace span '
          f'{span / 3600:.1f} h, about {span / args.speed / 60:.1f} min at {args.speed:g}x')
    if args.dry_run:
        result = emit(signals, lambda body: print(json.dumps(body)), args.speed, args.delay_ms,
                      sleep=lambda s: None)
    else:
        result = emit(signals, http_sender(args.url), args.speed, args.delay_ms)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
