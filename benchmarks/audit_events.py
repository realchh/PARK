#!/usr/bin/env python3
"""Audit Aima's CSV/ZIP without extracting it or assuming token-prefix identity."""
import argparse
from collections import Counter, defaultdict
import contextlib
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import zipfile

from characterize import quantile


@contextlib.contextmanager
def event_rows(path):
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as archive:
            members = [n for n in archive.namelist() if n.endswith('.csv') and not n.startswith('__MACOSX/')]
            if len(members) != 1:
                raise ValueError('Expected exactly one non-metadata CSV in the archive.')
            with archive.open(members[0]) as handle:
                with io.TextIOWrapper(handle, encoding='utf-8-sig', newline='') as text:
                    yield csv.DictReader(text)
    else:
        with path.open(encoding='utf-8-sig', newline='') as handle:
            yield csv.DictReader(handle)


def describe(values):
    return {'count': len(values), 'median': statistics.median(values),
            'p95': quantile(values, .95), 'min': min(values), 'max': max(values)} if values else {'count': 0}


def integer(value):
    number = float(value)
    if not math.isfinite(number) or number < 0 or not number.is_integer():
        raise ValueError(f'Invalid nonnegative token count: {value!r}')
    return int(number)


def audit(path):
    kinds, truths = Counter(), Counter()
    sessions = set()
    pending = defaultdict(list)
    prefixes, cache_sizes, leads, growth = [], [], [], []
    shrink_count = decreases = mismatches = unsorted = initial_signals = growth_mismatches = 0
    shrink_target_differences = 0
    previous_cache = {}
    accounting_fields = {'prefill_tokens', 'provider_cached_tokens'}
    accounting = Counter()
    previous_time = None
    first_time = last_time = None
    with event_rows(path) as reader:
        required = {'time', 'kind', 'sid', 'append_tokens', 'cache_tokens', 'shrinks_to', 'input_tokens', 'output_tokens', 'signal_truth'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Missing columns: {required-set(reader.fieldnames or [])}')
        fields = accounting_fields.intersection(reader.fieldnames or [])
        if fields and fields != accounting_fields:
            raise ValueError('Token-accounting extension requires both prefill_tokens and provider_cached_tokens.')
        for row in reader:
            t = float(row['time'])
            if not math.isfinite(t) or t < 0 or not row['sid']:
                raise ValueError('Invalid timestamp or empty session.')
            unsorted += previous_time is not None and t < previous_time
            previous_time = t
            first_time = t if first_time is None else min(first_time, t)
            last_time = t if last_time is None else max(last_time, t)
            sid, kind = row['sid'], row['kind']
            if kind not in {'request', 'agent_tool', 'awaiting', 'typing', 'away', 'closed'}:
                raise ValueError(f'Unexpected event kind: {kind}')
            sessions.add(sid)
            kinds[kind] += 1
            append = integer(row['append_tokens'])
            if kind != 'request':
                initial_signals += sid not in previous_cache
                truths[f"{kind}:{row['signal_truth'] or 'unspecified'}"] += 1
                if append:
                    raise ValueError('Non-request event changes token count.')
            if kind == 'typing':
                pending[sid].append(t)
            elif kind == 'request':
                cache = integer(row['cache_tokens'])
                input_tokens, output_tokens = integer(row['input_tokens']), integer(row['output_tokens'])
                if cache < append:
                    raise ValueError('Logical post-round cache smaller than append_tokens.')
                mismatches += cache != input_tokens + output_tokens
                if fields:
                    accounting['requests'] += 1
                    prefill = integer(row['prefill_tokens']) if row['prefill_tokens'] else None
                    cached = integer(row['provider_cached_tokens']) if row['provider_cached_tokens'] else None
                    accounting['prefill_missing'] += prefill is None
                    accounting['provider_cached_missing'] += cached is None
                    accounting['prefill_exceeds_input'] += prefill is not None and prefill > input_tokens
                    accounting['provider_cached_exceeds_input'] += cached is not None and cached > input_tokens
                    # These fields are not complementary; report this as descriptive, not invalid data.
                    accounting['prefill_plus_provider_cached_differs_from_input'] += (
                        prefill is not None and cached is not None and prefill + cached != input_tokens)
                    old = previous_cache.get(sid, 0)
                    expected = max(0, input_tokens - (cached or 0)) if cache < old else max(0, input_tokens - old)
                    # Export uses round_index order, whereas this audit sees time order.
                    accounting['prefill_formula_chronological_mismatches'] += prefill != expected
                shrink_count += bool(row['shrinks_to'])
                if row['shrinks_to']:
                    shrink_target_differences += integer(row['shrinks_to']) != cache - append
                if sid in previous_cache:
                    decreases += cache < previous_cache[sid]
                    growth_mismatches += append != max(0, cache - previous_cache[sid])
                previous_cache[sid] = cache
                # Exporter's logical accounting, not a verified reusable token prefix.
                prefixes.append(cache - append)
                cache_sizes.append(cache)
                growth.append(append)
                leads.extend(t - hint for hint in pending.pop(sid, []))
    return {'source': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'sessions': len(sessions), 'events': sum(kinds.values()), 'event_counts': dict(kinds),
            'time_span_s': last_time-first_time if first_time is not None else 0,
            'ordering_regressions': unsorted, 'cache_equals_input_plus_output_mismatches': mismatches,
            'shrink_markers': shrink_count, 'post_round_cache_decreases': decreases,
            'chronological_growth_mismatches': growth_mismatches,
            'shrink_target_vs_logical_prefix_differences': shrink_target_differences,
            'signals_before_first_request': initial_signals, 'signal_truth_counts': dict(truths),
            'token_accounting_extension': {'present': bool(fields), **dict(accounting)},
            'logical_prefix_tokens': describe(prefixes), 'post_round_cache_tokens': describe(cache_sizes),
            'append_tokens_including_output': describe(growth), 'typing_to_next_request_s': describe(leads),
            'typing_without_later_request': sum(map(len, pending.values())),
            'logical_prefix_calibration_coverage': {
                'zero_prefix_requests': sum(x == 0 for x in prefixes),
                'nonzero_prefixes_1K_to_16K': sum(1024 <= x <= 16384 for x in prefixes),
                'nonzero_prefixes_below_1K': sum(0 < x < 1024 for x in prefixes),
                'prefixes_above_16K': sum(x > 16384 for x in prefixes)},
            'limitations': ['Signals are generated/model-derived, not observed typing telemetry.',
                           'Token counts are from the source trace, not Qwen tokenizer IDs.',
                           'append_tokens includes output tokens: not equivalent to newly appended input tokens.',
                           'Logical cache size does not establish exact reusable-prefix identity.',
                           'shrinks_to and cache_tokens-append_tokens can differ; replay semantics require reconciliation.',
                           'Typing lead pairs each hint with the next same-session request, including spurious hints.']}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('data/events/events_q0.5_best_shrink1.csv.zip'))
    p.add_argument('--output', type=Path, default=Path('results/dataset-audit-01/report.json'))
    a = p.parse_args(argv)
    if a.output.exists():
        p.error('Output exists; choose a new report path.')
    report = audit(a.input)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    extension = report['token_accounting_extension']
    invalid_extension = any(extension.get(k, 0) for k in
                            ['prefill_missing', 'provider_cached_missing',
                             'prefill_exceeds_input', 'provider_cached_exceeds_input'])
    return int(bool(report['ordering_regressions'] or report['cache_equals_input_plus_output_mismatches']
                    or invalid_extension))


if __name__ == '__main__':
    raise SystemExit(main())
