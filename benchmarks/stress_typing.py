#!/usr/bin/env python3
"""Perturb typing hints on a fixed held-out workload and replay PARK on CPU."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import hashlib
import math
from pathlib import Path
import random

from replay_events import Config, Costs, Event, Replay, prepare, save_csv, save_json
from replay_calibration import PROFILES


ABANDONMENT_WINDOW_S = 60
DISCARD_AFTER_S = 2


@dataclass(frozen=True)
class Scenario:
    name: str
    drop_fraction: float = 0.
    delay_s: float = 0.
    extra_fraction: float = 0.
    report_discard: bool = False


SCENARIOS = (
    Scenario('clean'),
    Scenario('no_typing', drop_fraction=1.),
    Scenario('drop_half', drop_fraction=.5),
    Scenario('delay_10s', delay_s=10.),
    Scenario('delay_30s', delay_s=30.),
    Scenario('abandoned', extra_fraction=.5),
    Scenario('abandoned_with_discard', extra_fraction=.5, report_discard=True),
    Scenario('mixed', drop_fraction=.5, delay_s=10., extra_fraction=.5),
)


def perturb(events, scenario, seed):
    """Create scenarios offline. Replay receives only events available at its current time."""
    typing = [e.row for e in events if e.kind == 'typing']
    dropped = set(random.Random(seed).sample(typing, round(len(typing) * scenario.drop_fraction)))
    next_request = {}
    latest = {}
    for event in reversed(events):
        if event.kind == 'request':
            latest[event.sid] = event.time
        elif event.kind == 'typing':
            next_request[event.row] = latest.get(event.sid, float('inf'))

    result = []
    expired_before_delivery = delivered_late = 0
    for event in events:
        if event.row in dropped:
            continue
        if event.kind == 'typing' and scenario.delay_s:
            delivery = event.time + scenario.delay_s
            # Discard late hints once the corresponding request or observation window ends.
            if delivery >= next_request[event.row] or delivery > events[-1].time:
                expired_before_delivery += 1
                continue
            event = replace(event, time=delivery)
            delivered_late += 1
        result.append(event)

    # Insert false starts in otherwise quiet same-session gaps after a request.
    # One per gap, with no retained session event in the next 60 seconds.
    by_session = defaultdict(list)
    for event in result:
        by_session[event.sid].append(event)
    gaps = []
    for sid, session_events in by_session.items():
        session_events.sort(key=lambda event: (event.time, event.row))
        seen_request = False
        for previous, following in zip(session_events, session_events[1:]):
            seen_request |= previous.kind == 'request'
            if seen_request and following.time - previous.time > ABANDONMENT_WINDOW_S + 1:
                gaps.append((sid, previous.time + 1, following.time - ABANDONMENT_WINDOW_S))
    requested = round(len(typing) * scenario.extra_fraction)
    rng = random.Random(seed + 1009)
    extra = rng.sample(gaps, min(requested, len(gaps)))
    row = max(e.row for e in events) + 1
    for index, (sid, lower, upper) in enumerate(extra):
        start = rng.uniform(lower, upper)
        result.append(Event(start, 'typing', sid, row + 2 * index))
        if scenario.report_discard:
            result.append(Event(start + DISCARD_AFTER_S, 'typing_discarded', sid, row + 2 * index + 1))
    result.sort(key=lambda e: (e.time, e.row))
    # Verify all non-typing inputs, particularly every demand arrival, survive verbatim.
    unchanged = [e for e in events if e.kind != 'typing']
    assert [e for e in result if e.kind not in ('typing', 'typing_discarded')] == unchanged
    return result, dict(original_typing=len(typing), dropped=len(dropped),
                        delayed_delivered=delivered_late, too_late=expired_before_delivery,
                        injected_requested=requested, injected=len(extra),
                        discard_events=len(extra) if scenario.report_discard else 0)


def measure(events, costs, config, policy, window):
    run = Replay(costs, config, policy).run(events, observation_window=window)
    outcomes = Counter(row['prefix_outcome'] for row in run.requests)
    recovery_ms = defaultdict(float)
    for row in run.requests:
        recovery_ms[row['prefix_outcome']] += row['extra_recovery_proxy_ms']
    paths = ('no_reusable_prefix', 'gpu_hit', 'prefetch_inflight', 'restore_cpu',
             'restore_ssd', 'recompute_lost_prefix')
    return dict(**run.metrics,
                **{f'{path}_requests': outcomes[path] for path in paths},
                **{f'{path}_total_ms': recovery_ms[path] for path in paths},
                prefetch_gpu_mib_seconds=run.prefetch_gpu_mib_seconds,
                wasted_ready_prefetch_mib=run.counts['wasted_ready_prefetch_mib'],
                cancelled_prefetch_payload_mib=run.counts['cancelled_prefetch_payload_mib'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/events/events_q0.5_best_shrink1.csv.zip'))
    parser.add_argument('--calibration-root', type=Path, default=Path('results'))
    parser.add_argument('--profile', choices=PROFILES, default='legacy')
    parser.add_argument('--max-tokens', type=int, help='Whole-session limit, defaults to the profile maximum.')
    parser.add_argument('--gpu-mib', type=float, default=1024)
    parser.add_argument('--cpu-mib', type=float, default=3500)
    parser.add_argument('--ssd-mib', type=float, default=20000)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[11, 22, 33, 44, 55],
                        help='Perturbation seeds. Session selection and splits are fixed at seed 42.')
    args = parser.parse_args()
    if args.output.exists() or len(set(args.seeds)) != len(args.seeds):
        parser.error('Choose a new output path and unique perturbation seeds.')

    costs = Costs(args.calibration_root, args.profile)
    max_tokens = costs.max_tokens if args.max_tokens is None else args.max_tokens
    if not 0 < max_tokens <= costs.max_tokens:
        parser.error('Whole-session limit must be positive and within the selected profile.')
    capacities = (args.gpu_mib, args.cpu_mib, args.ssd_mib)
    if any(not math.isfinite(v) or v < 0 for v in capacities) or args.gpu_mib == 0:
        parser.error('Capacities must be finite and nonnegative, with a positive GPU budget.')
    config = Config(gpu_mib=args.gpu_mib, cpu_mib=args.cpu_mib, ssd_mib=args.ssd_mib)
    events, train, test, workload = prepare(args.input, max_tokens, 200, 42, .3)
    largest_mib = max(e.cache_tokens for e in events) * costs.mib_per_token
    if largest_mib > config.gpu_mib:
        parser.error(f'The largest selected cache needs {largest_mib:g} MiB of GPU capacity.')
    training = [e for e in events if e.sid in train]
    evaluation = [e for e in events if e.sid in test]
    window = (evaluation[0].time, evaluation[-1].time)
    ttl_scores = {}
    for ttl in (8, 16, 32, 64):
        run = Replay(costs, replace(config, ttl_s=ttl), 'ttl').run(training)
        ttl_scores[ttl] = run.metrics['total_extra_recovery_ms'] + config.holding_price * run.area['gpu']
    config = replace(config, ttl_s=min(ttl_scores, key=ttl_scores.get))

    rows = []
    clean, counts = perturb(evaluation, SCENARIOS[0], args.seeds[0])
    for policy in ('lru', 'ttl', 'park_no_signals'):
        rows.append(dict(scenario='clean', seed=None, expiry_s=None, **counts,
                         **measure(clean, costs, config, policy, window)))
    for scenario in SCENARIOS:
        seeds = args.seeds if 0 < scenario.drop_fraction < 1 or scenario.extra_fraction else args.seeds[:1]
        for seed in seeds:
            altered, counts = perturb(evaluation, scenario, seed)
            for expiry_s in (None, 5, 30, 60):
                result = measure(altered, costs, replace(config, typing_expiry_s=expiry_s), 'park', window)
                rows.append(dict(scenario=scenario.name, seed=seed, expiry_s=expiry_s, **counts, **result))

    args.output.mkdir(parents=True, exist_ok=False)
    save_csv(args.output / 'summary.csv', rows)
    save_json(args.output / 'metadata.json', dict(
        workload=workload, calibration_sources=costs.sources, config=vars(config),
        calibration_profile=costs.profile, first_measured_tokens=costs.first_measured_tokens,
        max_calibrated_tokens=costs.max_tokens, largest_selected_cache_mib=largest_mib,
        calibration_lookup_calls=dict(costs.calls), zero_anchor_interpolations=dict(costs.origin_interpolations),
        scenarios=[vars(s) for s in SCENARIOS], seeds=args.seeds, ttl_training_scores=ttl_scores,
        observation_window_s=window, no_submit_window_s=ABANDONMENT_WINDOW_S, discard_after_s=DISCARD_AFTER_S,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        replay_sha256=hashlib.sha256(Path(__file__).with_name('replay_events.py').read_bytes()).hexdigest(),
        calibration_loader_sha256=hashlib.sha256(Path(__file__).with_name('replay_calibration.py').read_bytes()).hexdigest(),
        scope='Logical replay with size-based reuse. Perturbations are synthetic scenarios.'))
    print(f'Wrote {len(rows)} comparisons for {rows[0]["requests"]} evaluation requests to {args.output}')


if __name__ == '__main__':
    main()
