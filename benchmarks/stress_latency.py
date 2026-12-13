#!/usr/bin/env python3
"""Delay, reorder and remove presence/lifecycle signals on a fixed held-out workload and replay PARK on CPU."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import math
from pathlib import Path
import random

from replay_events import Config, Costs, Replay, prepare, save_csv, save_json
from replay_calibration import PROFILES
from park.policy import TRIAGE_RULES
from stress_typing import measure


SIGNALS = ('typing', 'away', 'awaiting', 'agent_tool', 'closed')
LIFECYCLE = ('awaiting', 'agent_tool', 'closed')
JITTER = ('fixed', 'uniform', 'exponential')
COUNTS = ('original_signals', 'removed', 'delayed', 'too_late', 'late_delivered', 'reordered', 'dropped_stale')


@dataclass(frozen=True)
class Scenario:
    name: str
    delay_s: float = 0.
    jitter: str = 'fixed'
    jitter_s: float = 0.
    delayed: tuple[str, ...] = SIGNALS
    kept: tuple[str, ...] = SIGNALS
    stale: str = 'accept'  # 'drop' discards a signal overtaken by a later one from its session, like the live controller.
    late: str = 'discard'  # 'deliver' applies a signal even when it lands at or after its session's next request.

    def __post_init__(self):
        if (self.jitter not in JITTER or self.stale not in ('accept', 'drop') or self.late not in ('discard', 'deliver')
                or not set(self.delayed) <= set(SIGNALS) or not set(self.kept) <= set(SIGNALS)
                or not all(math.isfinite(v) and v >= 0 for v in (self.delay_s, self.jitter_s))):
            raise ValueError(f'Invalid latency scenario: {self.name}')

    @property
    def random(self):
        return self.jitter != 'fixed' and self.jitter_s > 0


LATENCY = (
    Scenario('clean'),
    Scenario('typing_10s', delay_s=10., delayed=('typing',)),  # Cross-check against stress_typing delay_10s.
    *(Scenario(f'all_{delay:g}s', delay_s=delay) for delay in (.1, 1., 5., 10., 30.)),
    Scenario('away_10s', delay_s=10., delayed=('away',)),
    Scenario('lifecycle_10s', delay_s=10., delayed=LIFECYCLE),
    Scenario('uniform_0_10s', jitter='uniform', jitter_s=10.),
    Scenario('uniform_0_10s_drop_stale', jitter='uniform', jitter_s=10., stale='drop'),
    Scenario('exponential_5s', jitter='exponential', jitter_s=5.),
    Scenario('exponential_5s_drop_stale', jitter='exponential', jitter_s=5., stale='drop'),
    Scenario('all_10s_deliver_late', delay_s=10., late='deliver'),
)
# Closed is kept in every ablation: all policies share it, so removing it would also change the baselines.
ABLATIONS = (
    *(Scenario(f'only_{kind}', kept=(kind, 'closed')) for kind in ('typing', 'away', 'awaiting', 'agent_tool')),
    *(Scenario(f'without_{kind}', kept=tuple(s for s in SIGNALS if s != kind))
      for kind in ('typing', 'away', 'awaiting', 'agent_tool')),
    Scenario('presence_only', kept=('typing', 'away', 'closed')),
    Scenario('lifecycle_only', kept=LIFECYCLE),
)
SCENARIOS = LATENCY + ABLATIONS


def jitter(rng, scenario):
    if scenario.jitter == 'uniform':
        return rng.uniform(0, scenario.jitter_s)
    if scenario.jitter == 'exponential' and scenario.jitter_s:
        return rng.expovariate(1 / scenario.jitter_s)
    return 0.


def perturb(events, scenario, seed):
    """Shift signal delivery offline. Requests and their times are never changed."""
    rng = random.Random(seed)
    next_request = {}
    latest = {}
    for event in reversed(events):
        if event.kind == 'request':
            latest[event.sid] = event.time
        else:
            next_request[event.row] = latest.get(event.sid, math.inf)

    counts = Counter()
    delivered = []
    for event in events:
        if event.kind == 'request':
            delivered.append(event)
            continue
        counts['original_signals'] += 1
        if event.kind not in scenario.kept:
            counts['removed'] += 1
            continue
        delay = scenario.delay_s + jitter(rng, scenario) if event.kind in scenario.delayed else 0.
        if delay:
            delivery = event.time + delay
            late = delivery >= next_request[event.row]
            # A signal past the observation window, or (by default) past its request, never arrives.
            if delivery > events[-1].time or (late and scenario.late == 'discard'):
                counts['too_late'] += 1
                continue
            counts['delayed'] += 1
            counts['late_delivered'] += late
            event = replace(event, time=delivery)
        delivered.append(event)
    delivered.sort(key=lambda e: (e.time, e.row))

    # Trace row order stands in for the emitter's per-session sequence number.
    result = []
    newest = {}
    for event in delivered:
        if event.kind != 'request':
            if event.row < newest.get(event.sid, -1):
                counts['reordered'] += 1
                if scenario.stale == 'drop':
                    counts['dropped_stale'] += 1
                    continue
            newest[event.sid] = max(event.row, newest.get(event.sid, -1))
        result.append(event)
    # Verify every demand arrival survives verbatim and in order.
    assert [e for e in result if e.kind == 'request'] == [e for e in events if e.kind == 'request']
    return result, {name: counts[name] for name in COUNTS}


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
                        help='Jitter seeds. Session selection and splits are fixed at seed 42.')
    parser.add_argument('--triage', choices=TRIAGE_RULES, nargs='+', default=['latest'],
                        help='Signal-conflict rules to compare; each reruns every PARK scenario.')
    args = parser.parse_args()
    if args.output.exists() or len(set(args.seeds)) != len(args.seeds) or len(set(args.triage)) != len(args.triage):
        parser.error('Choose a new output path and unique jitter seeds and triage rules.')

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

    def settings(scenario):
        return dict(scenario=scenario.name, delay_s=scenario.delay_s, jitter=scenario.jitter,
                    jitter_s=scenario.jitter_s, delayed_kinds='+'.join(scenario.delayed),
                    kept_kinds='+'.join(scenario.kept), stale=scenario.stale, late=scenario.late)

    rows = []
    clean, counts = perturb(evaluation, SCENARIOS[0], args.seeds[0])
    for policy in ('lru', 'ttl', 'park_no_signals'):
        rows.append(dict(**settings(SCENARIOS[0]), seed=None, triage=None, **counts,
                         **measure(clean, costs, config, policy, window)))
    for scenario in SCENARIOS:
        for seed in args.seeds if scenario.random else args.seeds[:1]:
            altered, counts = perturb(evaluation, scenario, seed)
            for rule in args.triage:
                rows.append(dict(**settings(scenario), seed=seed, triage=rule, **counts,
                                 **measure(altered, costs, replace(config, triage=rule), 'park', window)))

    args.output.mkdir(parents=True, exist_ok=False)
    save_csv(args.output / 'summary.csv', rows)
    save_json(args.output / 'metadata.json', dict(
        workload=workload, calibration_sources=costs.sources, config=vars(config),
        calibration_profile=costs.profile, first_measured_tokens=costs.first_measured_tokens,
        max_calibrated_tokens=costs.max_tokens, largest_selected_cache_mib=largest_mib,
        calibration_lookup_calls=dict(costs.calls), zero_anchor_interpolations=dict(costs.origin_interpolations),
        scenarios=[vars(s) for s in SCENARIOS], seeds=args.seeds, triage_rules=args.triage, ttl_training_scores=ttl_scores,
        observation_window_s=window,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        stress_typing_sha256=hashlib.sha256(Path(__file__).with_name('stress_typing.py').read_bytes()).hexdigest(),
        replay_sha256=hashlib.sha256(Path(__file__).with_name('replay_events.py').read_bytes()).hexdigest(),
        policy_sha256=hashlib.sha256(Path(__file__).resolve().parents[1].joinpath('park', 'policy.py').read_bytes()).hexdigest(),
        calibration_loader_sha256=hashlib.sha256(Path(__file__).with_name('replay_calibration.py').read_bytes()).hexdigest(),
        scope='Logical replay with size-based reuse. Signal delays, reordering and removals are synthetic scenarios.'))
    print(f'Wrote {len(rows)} comparisons for {rows[0]["requests"]} evaluation requests to {args.output}')


if __name__ == '__main__':
    main()
