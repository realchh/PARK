#!/usr/bin/env python3
"""Calibrated logical policy pilot on complete bounded sessions from Aima's trace.

Reports additional prefix-recovery delay, NOT full request TTFT. Variable-input
prefill, decode, queues, and bandwidth contention are outside this model.
"""
from __future__ import annotations

import argparse
import bisect
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import heapq
import json
import math
from pathlib import Path
import random
import statistics
import sys

from audit_events import event_rows, integer
from characterize import quantile
from characterize_demotion import save_csv, save_json
from replay_calibration import PROFILES, extended_points

# Support direct script execution from outside the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from park.policy import HeuristicConfig, ParkHeuristic


@dataclass(frozen=True)
class Event:
    time: float
    kind: str
    sid: str
    row: int
    input_tokens: int = 0
    output_tokens: int = 0
    cache_tokens: int = 0
    reusable_tokens: int = 0
    new_input_tokens: int = 0
    invalidation: str = ''


def prepare(path, max_tokens, max_sessions, seed, train_fraction):
    """Two streaming passes: select WHOLE sessions, then normalize their events."""
    stats = defaultdict(lambda: {'requests': 0, 'max_tokens': 0})
    kinds = Counter()
    previous_time = -math.inf
    with event_rows(path) as reader:
        required = {'time', 'kind', 'sid', 'append_tokens', 'input_tokens', 'output_tokens', 'cache_tokens', 'shrinks_to'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Missing required columns: {required-set(reader.fieldnames or [])}')
        for r in reader:
            t = float(r['time'])
            if not math.isfinite(t) or t < 0 or t < previous_time or not r['sid']:
                raise ValueError('Nonfinite/negative/unsorted time or empty session; fix source ordering first.')
            previous_time = t
            if r['kind'] not in {'request', 'agent_tool', 'awaiting', 'typing', 'away', 'closed'}:
                raise ValueError(f'Unknown event kind: {r["kind"]}')
            kinds[r['kind']] += 1
            s = stats[r['sid']]
            if r['kind'] == 'request':
                inp, out, cache = (integer(r[k]) for k in ['input_tokens', 'output_tokens', 'cache_tokens'])
                append = integer(r['append_tokens'])
                if cache != inp + out or cache < append:
                    raise ValueError('Invalid post-round input/output/cache accounting.')
                if r['shrinks_to']:
                    integer(r['shrinks_to'])
                s['requests'] += 1
                s['max_tokens'] = max(s['max_tokens'], inp, cache)
            elif integer(r['append_tokens']):
                raise ValueError('Signal event cannot append tokens.')
    eligible = sorted(sid for sid, s in stats.items() if s['requests'] >= 2 and s['max_tokens'] <= max_tokens)
    random.Random(seed).shuffle(eligible)
    selected = eligible[:max_sessions] if max_sessions else eligible
    if len(selected) < 4:
        raise ValueError('Fewer than four eligible complete sessions; cannot form a useful train/test pilot.')
    train_count = min(len(selected)-1, max(1, round(len(selected)*train_fraction)))
    train, test = set(selected[:train_count]), set(selected[train_count:])
    selected_set = train | test
    events = []
    previous_cache = {}
    flags = Counter()
    with event_rows(path) as reader:
        for row, r in enumerate(reader):
            if r['sid'] not in selected_set:
                continue
            sid, kind = r['sid'], r['kind']
            if kind != 'request':
                # signal_truth and future request times are deliberately NOT exposed.
                events.append(Event(float(r['time']), kind, sid, row))
                continue
            inp, out, cache, append = (integer(r[k]) for k in ['input_tokens', 'output_tokens', 'cache_tokens', 'append_tokens'])
            old = previous_cache.get(sid, 0)
            reasons = []
            if r['shrinks_to']:
                reasons.append('shrink_marker')
            if inp < old:
                reasons.append('input_shorter_than_previous_cache')
            if append != max(0, cache-old):
                reasons.append('chronological_growth_mismatch')
            reuse = 0 if reasons else min(old, inp)
            for reason in reasons:
                flags[reason] += 1
            flags['requests_invalidated'] += bool(reasons)
            previous_cache[sid] = cache
            events.append(Event(float(r['time']), kind, sid, row, inp, out, cache, reuse, inp-reuse, ','.join(reasons)))
    manifest = {'source': str(path), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'selection': 'complete sessions with >=2 requests and all input/post-round caches within max_tokens',
                'max_tokens': max_tokens, 'source_sessions': len(stats), 'source_events': sum(kinds.values()),
                'source_requests': kinds['request'], 'eligible_sessions': len(eligible),
                'excluded_oversize_sessions': sum(s['max_tokens'] > max_tokens for s in stats.values()),
                'excluded_too_short_sessions': sum(s['requests'] < 2 for s in stats.values()),
                'selected_sessions': len(selected), 'selected_events': len(events),
                'selected_requests': sum(e.kind == 'request' for e in events),
                'training_sessions': len(train), 'evaluation_sessions': len(test),
                'selected_train_sessions': sorted(train), 'selected_test_sessions': sorted(test),
                'normalization_flags': dict(flags), 'seed': seed, 'train_fraction': train_fraction,
                'scope': 'selection is offline; runtime policies receive only causal event fields'}
    return events, train, test, manifest


class Costs:
    def __init__(self, root, profile='legacy'):
        if profile not in PROFILES:
            raise ValueError(f'Unknown calibration profile: {profile}')
        self.profile = profile
        self.curves, self.sources = {}, {}
        self.calls = Counter()
        self.origin_interpolations = Counter()
        if profile in ('legacy', 'native'):
            base = self._load_legacy(root)
        else:
            base = None
        if profile != 'legacy':
            vertices, sources, base = extended_points(root, profile, base)
            for name, values in vertices.items():
                prior = dict(self.curves.get(name, [])[1:])
                if prior.keys() & values.keys():
                    raise ValueError(f'Duplicate measured calibration points: {name}')
                self.add(name, {**prior, **values})
            self.sources.update(sources)
        self.model = base['arguments']['model']
        self.revision = base['model_commit']
        cfg = base['model_config']
        if base['arguments']['dtype'] not in ['float16', 'bfloat16']:
            raise ValueError('KV size model requires FP16/BF16 calibration.')
        self.mib_per_token = (2 * cfg['num_hidden_layers'] * cfg['num_key_value_heads'] *
                              (cfg['hidden_size']//cfg['num_attention_heads']) * 2 / 2**20)
        self.max_tokens = min(points[-1][0] for points in self.curves.values())
        self.first_measured_tokens = {name: points[1][0] for name, points in self.curves.items()}

    def _load_legacy(self, root):
        metas = {}
        for name in ['cpu-gpu-01', 'disk-fadvise-01', 'demotion-01', 'prefetch-cpu-01', 'prefetch-disk-01']:
            p = root/name
            meta = json.loads((p/'metadata.json').read_text())
            if meta['status'] != 'complete':
                raise ValueError(f'Incomplete calibration: {p}')
            metas[name] = meta
            files = ['metadata.json', 'summary.csv']
            self.sources[name] = {f: hashlib.sha256((p/f).read_bytes()).hexdigest() for f in files}
        base = metas['cpu-gpu-01']
        uuid = base['selected_gpu']['uuid']
        for name, meta in metas.items():
            other_uuid = (meta.get('selected_gpu') or meta.get('gpu'))['uuid']
            if other_uuid != uuid or meta['arguments'].get('dtype') != base['arguments']['dtype']:
                raise ValueError(f'GPU/dtype calibration mismatch: {name}')
            revision = meta.get('model_commit', meta['arguments'].get('revision'))
            if revision != base['model_commit']:
                raise ValueError(f'Model revision mismatch: {name}')
        with (root/'cpu-gpu-01'/'summary.csv').open() as f:
            rows = {(int(r['prefix_tokens']), r['mode']): r for r in csv.DictReader(f)}
        lengths = sorted(n for n, mode in rows if mode == 'gpu')
        self.add('recompute', {n: max(0., float(rows[n, 'recompute']['ttft_ms_median'])-
                                             float(rows[n, 'gpu']['ttft_ms_median'])) for n in lengths})
        for tier in ['cpu', 'disk']:
            with (root/f'prefetch-{tier}-01'/'summary.csv').open() as f:
                selected = [r for r in csv.DictReader(f) if r['tier']==tier and float(r['lead_multiplier'])==0]
                if any(int(r['samples']) != int(r['usable_samples']) for r in selected):
                    raise ValueError(f'Incomplete/late asynchronous calibration: {tier}')
                values = {int(r['prefix_tokens']): float(r['signal_to_ready_ms_median']) for r in selected}
            self.add(tier, values)
        with (root/'demotion-01'/'summary.csv').open() as f:
            self.add('demote', {int(r['prefix_tokens']): float(r['copy_ms_median'])
                                for r in csv.DictReader(f) if r['condition']=='copy_reused' and r['phase']=='steady'})
        writes = defaultdict(list)
        path = root/'disk-fadvise-01'/'preparation.json'
        self.sources['disk-fadvise-01']['preparation.json'] = hashlib.sha256(path.read_bytes()).hexdigest()
        for r in json.loads(path.read_text()):
            if r['mode']=='disk':
                writes[r['prefix_tokens']].append(r['disk_write_fsync_ms'])
        self.add('write', {n: statistics.median(v) for n,v in writes.items()})
        return base

    def add(self, name, values):
        if not values or any(not math.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError(f'Invalid calibration curve: {name}')
        self.curves[name] = [(0, 0.)] + sorted(values.items())

    def get(self, name, tokens):
        points = self.curves[name]
        if tokens < 0 or tokens > points[-1][0]:
            raise ValueError(f'Out-of-range calibration lookup: {name}, {tokens}; no extrapolation allowed.')
        self.calls[name] += 1
        if tokens == 0:
            return 0.
        if tokens < points[1][0]:
            self.origin_interpolations[name] += 1
        i = bisect.bisect_left([p[0] for p in points], tokens)
        if points[i][0] == tokens:
            return points[i][1]
        (a, x), (b, y) = points[i-1], points[i]
        return x + (y-x) * (tokens-a)/(b-a)


@dataclass
class Config:
    gpu_mib: float = 1024
    cpu_mib: float = 3500
    ssd_mib: float = 20000
    ttl_s: float = 16
    holding_price: float = .0005  # ms per MiB-second, exposed modelling weight
    horizon_s: float = 30
    idle_s: float = 8
    closed_shared: bool = True
    typing_expiry_s: float | None = None
    triage: str = 'latest'


@dataclass
class Cache:
    sid: str
    tokens: int = 0
    tier: str = 'deleted'
    last: float = -1e30
    state: str = 'idle'
    signal_at: float = 0
    pending: float | None = None
    version: int = 0
    generation: int = 0
    maintenance: int = 0
    prefetched: bool = False
    typing_generation: int = 0
    activity: str = 'idle'
    activity_at: float = -1e30
    lifecycle: str = 'idle'
    lifecycle_at: float = -1e30


class Replay:
    def __init__(self, costs, config, policy):
        self.costs, self.cfg, self.policy = costs, config, policy
        self.heuristic = ParkHeuristic(HeuristicConfig(holding_price=config.holding_price,
                                                      horizon_s=config.horizon_s, idle_s=config.idle_s,
                                                      triage=config.triage))
        self.cache = {}
        self.now = 0.
        self.area = Counter()
        self.peak = Counter()
        self.counts = Counter()
        self.moves = Counter()
        self.queue = []
        self.sequence = 0
        self.protected = None
        self.prefetch_gpu_mib_seconds = 0.
        self.requests, self.actions = [], []

    def size(self, c):
        return c.tokens*self.costs.mib_per_token

    def usage(self, tier):
        return sum(self.size(c) for c in self.cache.values()
                   if c.tier == tier or (tier=='gpu' and c.pending is not None))

    def advance(self, t):
        if t < self.now-1e-9:
            raise RuntimeError('Replay clock moved backwards.')
        for tier in ['gpu','cpu','ssd']:
            used = self.usage(tier)
            self.area[tier] += used*(t-self.now)
            self.peak[tier] = max(self.peak[tier],used)
        self.prefetch_gpu_mib_seconds += sum(self.size(c) for c in self.cache.values()
                                             if c.prefetched) * (t-self.now)
        self.now = t

    def log(self, action, c, reason=''):
        self.actions.append(dict(time_s=self.now, session=c.sid, action=action, reason=reason))

    def schedule(self, t, action, c, marker):
        self.sequence += 1
        heapq.heappush(self.queue,(t,self.sequence,action,c.sid,marker))

    def probability(self, c):
        return self.heuristic.probability(c.state, c.signal_at, self.now)

    def consume_prefetch(self, c, used=False):
        if c.prefetched:
            self.counts['prefetch_used' if used else 'prefetch_wasted'] += 1
            if not used:
                key = 'cancelled_prefetch_payload_mib' if c.pending is not None else 'wasted_ready_prefetch_mib'
                self.counts[key] += self.size(c)
            c.prefetched = False

    def cancel(self, c):
        if c.pending is not None:
            self.consume_prefetch(c)
            c.pending = None
            c.version += 1
            self.counts['prefetch_cancelled'] += 1

    def signal(self, c, kind):
        """Record a signal on its channel; resolve both channels unless the newest signal wins outright."""
        kind = self.heuristic.tool_round(c.lifecycle, kind)
        if kind in ('typing', 'away', 'idle'):
            c.activity, c.activity_at = kind, self.now
        else:
            c.lifecycle, c.lifecycle_at = kind, self.now
        if self.cfg.triage == 'latest':
            c.state, c.signal_at = ('idle' if kind == 'request' else kind), self.now
        else:
            c.state, c.signal_at = self.heuristic.triage(c.activity, c.activity_at, c.lifecycle, c.lifecycle_at, self.now)

    def withdraw_typing(self, c, reason):
        c.typing_generation += 1
        if self.cfg.triage != 'latest' and c.activity == 'typing':
            self.signal(c, 'idle')
        elif c.state == 'typing':
            c.state, c.signal_at = 'idle', self.now
        if c.pending is not None:
            self.cancel(c)
            self.log('prefetch_cancel', c, reason)
        elif c.prefetched and c.tier == 'gpu':
            self.demote(c, reason)

    def move(self, c, target, reason):
        source = c.tier
        if target == source:
            return
        if source == 'gpu':
            self.consume_prefetch(c)
        if source != 'deleted' and target != 'deleted':
            self.moves[f'{source}_to_{target}_mib'] += self.size(c)
            if source=='gpu':
                self.counts['demotion_nominal_ms'] += self.costs.get('demote',c.tokens)
            if target=='ssd':
                self.counts['write_nominal_ms'] += self.costs.get('write',c.tokens)
        c.tier = target
        self.log(f'{source}_to_{target}',c,reason)

    def lower_room(self, target, amount, exclude):
        budget = self.cfg.cpu_mib if target=='cpu' else self.cfg.ssd_mib
        while self.usage(target)+amount > budget+1e-7:
            candidates = [c for c in self.cache.values()
                          if c.tier==target and c.sid!=exclude and c.sid!=self.protected]
            if not candidates:
                return False
            c = min(candidates,key=lambda x:(x.last,x.sid))
            self.cancel(c)
            if target=='cpu' and self.size(c)<=self.cfg.ssd_mib and self.lower_room('ssd',self.size(c),c.sid):
                self.move(c,'ssd','cpu_pressure')
            else:
                self.move(c,'deleted',f'{target}_pressure')
        return True

    def demote(self, c, reason):
        if c.tier!='gpu':
            return
        self.counts['demotions'] += 1
        self.counts['gpu_pressure_demotions'] += reason=='gpu_pressure'
        if self.size(c)<=self.cfg.cpu_mib and self.lower_room('cpu',self.size(c),c.sid):
            self.move(c,'cpu',reason)
        elif self.size(c)<=self.cfg.ssd_mib and self.lower_room('ssd',self.size(c),c.sid):
            self.move(c,'ssd',reason)
        else:
            self.move(c,'deleted',reason)

    def gpu_room(self, target_mib, owner):
        previous = self.protected
        self.protected = owner
        try:
            self._gpu_room(target_mib,owner)
        finally:
            self.protected = previous

    def _gpu_room(self, target_mib, owner):
        if target_mib > self.cfg.gpu_mib+1e-7:
            raise ValueError('Single logical cache exceeds GPU budget; partial-prefix residency is not modelled.')
        while True:
            own = self.cache.get(owner)
            own_size = self.size(own) if own and (own.tier=='gpu' or own.pending is not None) else 0.
            if self.usage('gpu')-own_size+target_mib <= self.cfg.gpu_mib+1e-7:
                return
            candidates = [c for c in self.cache.values() if c.sid!=owner and (c.tier=='gpu' or c.pending is not None)]
            if not candidates:
                raise RuntimeError('No eligible GPU victim.')
            if self.policy=='park':
                c = min(candidates,key=lambda x:(self.probability(x),x.last,x.sid))
            else:
                c = min(candidates,key=lambda x:(x.last,x.sid))
            if c.pending is not None:
                self.cancel(c)
            else:
                self.demote(c,'gpu_pressure')

    def prefetch(self, c):
        if c.tier not in ['cpu','ssd'] or c.pending is not None or not c.tokens:
            return
        cost = self.costs.get('cpu' if c.tier=='cpu' else 'disk',c.tokens)
        if not self.heuristic.should_prefetch(c.state, c.signal_at, self.now, cost, self.size(c)):
            return
        self.gpu_room(self.size(c),c.sid)
        # Making room can evict this source from CPU/SSD indirectly: recheck.
        if c.tier not in ['cpu','ssd']:
            return
        cost = self.costs.get('cpu' if c.tier=='cpu' else 'disk',c.tokens)
        self.moves[f'{c.tier}_to_gpu_mib'] += self.size(c)
        c.pending = self.now+cost/1000
        c.version += 1
        c.prefetched = True
        self.counts['prefetch_launched'] += 1
        self.schedule(c.pending,'prefetch',c,c.version)
        self.log('prefetch_start',c)

    def maintenance(self, c, t=None):
        if self.policy not in ['park','park_no_signals'] or c.tier!='gpu' or not c.tokens:
            return
        c.maintenance += 1
        self.schedule(t if t is not None else self.now+self.cfg.horizon_s,'maintenance',c,c.maintenance)

    def internal(self, item):
        _,_,kind,sid,marker = item
        c = self.cache[sid]
        if kind=='prefetch' and c.pending is not None and marker==c.version:
            c.pending = None
            c.tier = 'gpu'
            self.log('prefetch_ready',c)
            self.maintenance(c)
        elif kind=='ttl' and marker==c.generation and c.tier=='gpu':
            self.demote(c,'ttl')
        elif kind == 'typing_expiry' and marker == c.typing_generation:
            self.withdraw_typing(c, 'typing_expired')
        elif kind=='maintenance' and marker==c.maintenance and c.tier=='gpu':
            if self.heuristic.should_demote(c.state, c.signal_at, self.now,
                                            self.costs.get('cpu',c.tokens), self.size(c)):
                self.demote(c,'low_expected_reuse')
            else:
                self.maintenance(c)

    def request(self, e):
        c = self.cache.setdefault(e.sid,Cache(e.sid))
        c.typing_generation += 1
        if e.invalidation:
            self.cancel(c)
            self.consume_prefetch(c)
            self.move(c,'deleted','history_invalidation')
            c.tokens = 0
            self.counts['history_invalidations'] += 1
        extra = 0.
        outcome = 'no_reusable_prefix'
        if e.reusable_tokens:
            if c.pending is not None:
                extra = max(0.,(c.pending-self.now)*1000)
                self.consume_prefetch(c,used=True)
                self.cancel(c)
                outcome = 'prefetch_inflight'
                c.tier = 'gpu'
            elif c.tier=='gpu':
                self.consume_prefetch(c,used=True)
                outcome = 'gpu_hit'
            elif c.tier in ['cpu','ssd']:
                extra = self.costs.get('cpu' if c.tier=='cpu' else 'disk',e.reusable_tokens)
                outcome = 'restore_'+c.tier
                self.moves[f'{c.tier}_to_gpu_mib'] += e.reusable_tokens*self.costs.mib_per_token
            else:
                extra = self.costs.get('recompute',e.reusable_tokens)
                outcome = 'recompute_lost_prefix'
                self.counts['recomputed_prefix_tokens'] += e.reusable_tokens
        self.gpu_room(e.cache_tokens*self.costs.mib_per_token,c.sid)
        c.tier, c.tokens = 'gpu', e.cache_tokens
        c.last = self.now
        self.signal(c, 'request')
        c.generation += 1
        if self.policy=='ttl':
            self.schedule(self.now+self.cfg.ttl_s,'ttl',c,c.generation)
        self.maintenance(c,self.now+self.cfg.idle_s)
        self.requests.append(dict(row=e.row,time_s=e.time,session=e.sid,input_tokens=e.input_tokens,
                                  output_tokens=e.output_tokens,cache_tokens=e.cache_tokens,
                                  assumed_reusable_tokens=e.reusable_tokens,new_input_tokens=e.new_input_tokens,
                                  invalidation=e.invalidation,prefix_outcome=outcome,extra_recovery_proxy_ms=extra))

    def external(self, e):
        if e.kind=='request':
            self.request(e)
            return
        c = self.cache.get(e.sid)
        if c is None:
            self.counts['signals_before_cache'] += 1
            return
        if e.kind=='closed' and self.cfg.closed_shared:
            c.typing_generation += 1
            self.cancel(c)
            self.consume_prefetch(c)
            self.move(c,'deleted','shared_close_hint')
        elif self.policy == 'park' and e.kind == 'typing_discarded':
            self.withdraw_typing(c, 'typing_discarded')
        elif self.policy=='park' and e.kind in ['typing','away','awaiting','agent_tool']:
            self.signal(c, e.kind)
            if e.kind=='typing':
                self.prefetch(c)
                if self.cfg.typing_expiry_s is not None:
                    c.typing_generation += 1
                    self.schedule(self.now + self.cfg.typing_expiry_s, 'typing_expiry', c, c.typing_generation)
            elif e.kind=='away' and c.tier=='gpu':
                self.demote(c,'away_hint')

    def run(self, events, *, observation_window=None):
        if not events:
            raise ValueError('Empty replay split.')
        start, end = observation_window or (events[0].time, events[-1].time)
        if start > events[0].time or end < events[-1].time:
            raise ValueError('Observation window must contain all replay events.')
        self.now = start
        for e in events:
            while self.queue and self.queue[0][0]<=e.time:
                item = heapq.heappop(self.queue)
                self.advance(item[0])
                self.internal(item)
            self.advance(e.time)
            self.external(e)
            for tier,budget in [('gpu',self.cfg.gpu_mib),('cpu',self.cfg.cpu_mib),('ssd',self.cfg.ssd_mib)]:
                if self.usage(tier)>budget+1e-6:
                    raise RuntimeError(f'Capacity invariant failed: {tier}')
                self.peak[tier] = max(self.peak[tier],self.usage(tier))
        if end > self.now:
            while self.queue and self.queue[0][0] <= end:
                item = heapq.heappop(self.queue)
                self.advance(item[0])
                self.internal(item)
            self.advance(end)
        duration = max(end-start,1e-9)
        values = [r['extra_recovery_proxy_ms'] for r in self.requests]
        resumed = [r['extra_recovery_proxy_ms'] for r in self.requests if r['assumed_reusable_tokens']>0]
        self.metrics = {'policy':self.policy,'requests':len(values),'resumed_requests':len(resumed),
                        'mean_extra_recovery_ms':statistics.mean(values), 'p95_extra_recovery_ms':quantile(values,.95),
                        'p99_extra_recovery_ms':quantile(values,.99),
                        'requests_with_recovery_delay':sum(v>0 for v in values),
                        'mean_resumed_extra_recovery_ms':statistics.mean(resumed) if resumed else None,
                        'p95_resumed_extra_recovery_ms':quantile(resumed,.95) if resumed else None,
                        'total_extra_recovery_ms':sum(values),'duration_s':duration,
                        **{f'{tier}_mib_seconds':self.area[tier] for tier in ['gpu','cpu','ssd']},
                        **{f'{tier}_average_mib':self.area[tier]/duration for tier in ['gpu','cpu','ssd']},
                        **{f'{tier}_peak_mib':self.peak[tier] for tier in ['gpu','cpu','ssd']},
                        'migration_gib':sum(self.moves.values())/1024,
                        'prefetch_launched':self.counts['prefetch_launched'],
                        'prefetch_used':self.counts['prefetch_used'],'prefetch_wasted':self.counts['prefetch_wasted'],
                        'prefetch_unused_at_end':sum(c.prefetched for c in self.cache.values()),
                        'gpu_pressure_demotions':self.counts['gpu_pressure_demotions'],
                        'recomputed_prefix_tokens':self.counts['recomputed_prefix_tokens'],
                        'demotion_nominal_ms':self.counts['demotion_nominal_ms'],
                        'write_nominal_ms':self.counts['write_nominal_ms']}
        if self.metrics['prefetch_launched'] != (self.metrics['prefetch_used']+
                self.metrics['prefetch_wasted']+self.metrics['prefetch_unused_at_end']):
            raise RuntimeError('Prefetch accounting invariant failed.')
        return self


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('data/events/events_q0.5_best_shrink1.csv.zip'))
    p.add_argument('--calibration-root',type=Path,default=Path('results'))
    p.add_argument('--profile', choices=PROFILES, default='legacy', help='Cost configuration for the replay.')
    p.add_argument('--output',type=Path,default=Path('results/replay-pilot-01'))
    p.add_argument('--reuse-assumption',choices=['size-upper-bound'])
    p.add_argument('--max-tokens',type=int,help='Whole-session cache limit. Defaults to the selected profile maximum.')
    p.add_argument('--max-sessions',type=int,default=200,help='0 selects all eligible complete sessions.')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--train-fraction',type=float,default=.3)
    p.add_argument('--gpu-mib',type=float,default=1024)
    p.add_argument('--cpu-mib',type=float,default=3500)
    p.add_argument('--ssd-mib',type=float,default=20000)
    p.add_argument('--ttl-grid',type=float,nargs='+',default=[8,16,32,64])
    p.add_argument('--holding-price',type=float,default=.0005,help='TTL tuning/heuristic weight, ms per GPU MiB-second.')
    p.add_argument('--ignore-closed',action='store_true',help='Ignore close hints for ALL policies.')
    p.add_argument('--dry-run',action='store_true')
    a = p.parse_args(argv)
    if not a.dry_run and a.reuse_assumption is None:
        p.error('Acknowledge the logical proxy explicitly with --reuse-assumption size-upper-bound.')
    positive=[a.gpu_mib,*a.ttl_grid] + ([a.max_tokens] if a.max_tokens is not None else [])
    nonnegative=[a.cpu_mib,a.ssd_mib,a.holding_price,a.max_sessions]
    if any(not math.isfinite(x) or x<=0 for x in positive) or any(not math.isfinite(x) or x<0 for x in nonnegative):
        p.error('Invalid capacity/range/TTL/weight.')
    if not 0<a.train_fraction<1 or len(set(a.ttl_grid))!=len(a.ttl_grid):
        p.error('Require 0 < train fraction < 1 and unique TTL candidates.')
    return a


def main(argv=None):
    a = arguments(argv)
    try:
        costs = Costs(a.calibration_root, a.profile)
        if a.max_tokens is None:
            a.max_tokens = costs.max_tokens
        if a.max_tokens>costs.max_tokens:
            raise ValueError('Requested workload limit exceeds calibration range; extrapolation is not supported.')
        events,train,test,manifest = prepare(a.input,a.max_tokens,a.max_sessions,a.seed,a.train_fraction)
        if a.gpu_mib+1e-7<max(e.cache_tokens for e in events)*costs.mib_per_token:
            raise ValueError('GPU budget cannot hold the largest selected session; increase --gpu-mib.')
        if a.dry_run:
            preview = {k:v for k,v in manifest.items() if not k.endswith('_sessions') or isinstance(v,int)}
            print(json.dumps(dict(profile=costs.profile, first_measured_tokens=costs.first_measured_tokens, **preview),indent=2))
            print('No replay or output writes performed. Pass --reuse-assumption size-upper-bound to run.')
            return 0
        if a.output.exists():
            raise ValueError('Output already exists; choose a new directory.')
        a.output.mkdir(parents=True)
        metadata = {'status':'running','started_utc':datetime.now(timezone.utc).isoformat(),
                    'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                    'harness_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    'calibration_loader_sha256':hashlib.sha256(Path(__file__).with_name('replay_calibration.py').read_bytes()).hexdigest(),
                    'calibration_sources':costs.sources,'model':costs.model,'model_revision':costs.revision,
                    'calibration_profile':costs.profile,'first_measured_tokens':costs.first_measured_tokens,
                    'mib_per_token':costs.mib_per_token,
                    'limitations':['Logical size-based reuse upper bound; no verified token identity.',
                       'Shrink/input-drop/accounting anomalies conservatively invalidate all reuse.',
                       'Input/output token counts are source-model units, treated as Qwen-equivalent in this pilot.',
                       'Extra prefix-recovery proxy only; variable new-input prefill and decode omitted.',
                       'Cache changes occur at request timestamps; generated outputs become resident immediately.',
                       'Demotion/write delays are recorded, not simulated as pending transfers or request stalls.',
                       'No compute queues, link contention, shared prefixes, or production block allocator.',
                       'Pooled pinned memory assumed; SSD write costs have only setup calibration samples.',
                       'Piecewise-linear interpolation, with a modeled zero-cost anchor below the first measured point.',
                       'Complete bounded-session selection is a biased pilot, not representative of the full dataset.',
                       'Close hints shared across policies unless globally disabled; PARK ablation omits other signals.',
                       'Pending prefetch has double residency; cancellation charges full nominal transfer volume.']}
        save_json(a.output/'metadata.json',metadata)
        save_json(a.output/'workload.json',manifest)
        save_csv(a.output/'normalized_events.csv',[vars(e) for e in events])
        training=[e for e in events if e.sid in train]
        evaluation=[e for e in events if e.sid in test]
        tuning=[]
        for ttl in a.ttl_grid:
            cfg=Config(a.gpu_mib,a.cpu_mib,a.ssd_mib,ttl,a.holding_price,closed_shared=not a.ignore_closed)
            run=Replay(costs,cfg,'ttl').run(training)
            objective=run.metrics['total_extra_recovery_ms']+a.holding_price*run.area['gpu']
            tuning.append({'ttl_s':ttl,'training_objective_ms':objective,**run.metrics})
        chosen=min(tuning,key=lambda r:(r['training_objective_ms'],r['ttl_s']))['ttl_s']
        save_csv(a.output/'ttl_training.csv',tuning)
        cfg=Config(a.gpu_mib,a.cpu_mib,a.ssd_mib,chosen,a.holding_price,closed_shared=not a.ignore_closed)
        results=[]
        baseline=None
        for policy in ['lru','ttl','park','park_no_signals']:
            run=Replay(costs,cfg,policy).run(evaluation)
            per_session=defaultdict(list)
            for r in run.requests:
                per_session[r['session']].append(r['extra_recovery_proxy_ms'])
            means={sid:statistics.mean(v) for sid,v in per_session.items()}
            if baseline is None:
                baseline=means
            regressions=[{'session':sid,'mean_extra_recovery_ms':means[sid],
                          'regression_vs_lru_ms':means[sid]-baseline[sid]} for sid in sorted(means)]
            run.metrics['max_session_mean_regression_vs_lru_ms']=max(r['regression_vs_lru_ms'] for r in regressions)
            run.metrics['ttl_s']=chosen if policy=='ttl' else None
            results.append(run.metrics)
            save_csv(a.output/f'{policy}_requests.csv',run.requests)
            save_json(a.output/f'{policy}_actions.json',run.actions)
            save_csv(a.output/f'{policy}_sessions.csv',regressions)
        save_csv(a.output/'summary.csv',results)
        metadata.update(status='complete',chosen_ttl_s=chosen,
                        tuning_objective='training total extra recovery ms + holding_price * GPU MiB-seconds',
                        calibration_lookup_calls=dict(costs.calls),
                        zero_anchor_interpolations=dict(costs.origin_interpolations),
                        finished_utc=datetime.now(timezone.utc).isoformat())
        if costs.profile in ('legacy', 'native'):
            metadata['below_1K_zero_anchor_interpolations'] = dict(costs.origin_interpolations)
        save_json(a.output/'metadata.json',metadata)
        print(json.dumps({'output':str(a.output),'chosen_ttl_s':chosen,'selected_requests':manifest['selected_requests'],
                          'evaluation_requests':results[0]['requests'],'summary':results},indent=2))
        return 0
    except (OSError,ValueError,KeyError,RuntimeError) as exc:
        print(f'Replay stopped: {exc}',file=sys.stderr)
        return 1


if __name__=='__main__':
    raise SystemExit(main())
