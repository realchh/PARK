"""List the busiest replay windows in the dataset, to pick --start for real-time (--speed 1) runs.

A window is busy when many sessions send requests in it (they compete for GPU memory) and many
more are open but idle (their caches are what PARK decides to keep, demote or release).
Windows are ranked by sessions sending, then requests, and the top ones do not overlap.
Sessions are selected as in generate_requests.py: those needing more than --cap are dropped
unless --keep-long.
"""
import argparse
from bisect import bisect_left
import json
from pathlib import Path

from generate_requests import CAP, load_requests


def busy_windows(sessions, hours=1.0, step_min=10.0, top=10):
    requests = sorted((q for rs in sessions.values() for q in rs), key=lambda q: q.trace_time)
    if not requests:
        return []
    times = [q.trace_time for q in requests]
    firsts = sorted(min(q.trace_time for q in rs) for rs in sessions.values())
    lasts = sorted(max(q.trace_time for q in rs) for rs in sessions.values())
    width, step = hours * 3600, step_min * 60
    windows = []
    start = times[0]
    while start <= times[-1]:
        end = start + width
        inside = requests[bisect_left(times, start):bisect_left(times, end)]
        if inside:
            windows.append({'start': round(start, 3), 'hours': hours,
                            'sessions_sending': len({q.session_id for q in inside}),
                            'sessions_open': bisect_left(firsts, end) - bisect_left(lasts, start),
                            'requests': len(inside),
                            'prompt_tokens': sum(q.input_tokens for q in inside)})
        start += step
    windows.sort(key=lambda w: (-w['sessions_sending'], -w['requests'], w['start']))
    chosen = []
    for w in windows:
        if all(abs(w['start'] - c['start']) >= width for c in chosen):
            chosen.append(w)
            if len(chosen) == top:
                break
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--events', type=Path, default=Path('data/events/events_q0.5_best_shrink1_n200.csv'))
    ap.add_argument('--hours', type=float, default=1.0, help='window length in trace hours')
    ap.add_argument('--step-min', type=float, default=10.0, help='slide windows by this many minutes')
    ap.add_argument('--top', type=int, default=10)
    ap.add_argument('--cap', type=int, default=CAP)
    ap.add_argument('--keep-long', action='store_true', help='include sessions longer than --cap')
    ap.add_argument('--json', action='store_true', help='print JSON lines instead of a table')
    args = ap.parse_args()

    sessions, dropped = load_requests(args.events, drop_over=None if args.keep_long else args.cap)
    windows = busy_windows(sessions, args.hours, args.step_min, args.top)
    if args.json:
        for w in windows:
            print(json.dumps(w))
        return
    print(f'{len(sessions)} sessions ({len(dropped)} over {args.cap} tokens dropped); '
          f'top {len(windows)} non-overlapping {args.hours:g} h windows')
    print(f"{'--start':>12} {'sending':>8} {'open':>6} {'requests':>9} {'prompt tokens':>14}")
    for w in windows:
        print(f"{w['start']:>12.0f} {w['sessions_sending']:>8} {w['sessions_open']:>6} "
              f"{w['requests']:>9} {w['prompt_tokens']:>14,}")


if __name__ == '__main__':
    main()
