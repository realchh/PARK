"""Compare live trace runs on foreground requests with identical token prompts."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

from generate_requests import quantile


def read_run(path):
    summary = json.loads((path / 'summary.json').read_text())
    rows = {}
    with (path / 'requests.jsonl').open() as log:
        for line in log:
            row = json.loads(line)
            key = (row['session_id'], row['round_index'])
            if key in rows:
                raise ValueError(f'Duplicate request identity in {path}: {key}')
            rows[key] = row
    return summary, rows


def usable(row):
    return ('error' not in row and 'ttft_ms' in row
            and row.get('returned_token_ids') == row['max_tokens']
            and row.get('output_tokens') == row['max_tokens'])


def check_workload(summaries):
    fields = ('events', 'model', 'start', 'hours', 'speed', 'sessions', 'seed', 'cap', 'keep_long', 'delay_ms', 'stream')
    settings = [tuple(summary['settings'].get(key) for key in fields) for summary in summaries]
    if any(setting != settings[0] for setting in settings[1:]):
        raise ValueError('The trace workload settings differ across arms.')


def compare(control, signal):
    off, off_rows = read_run(control)
    on, on_rows = read_run(signal)
    check_workload((off, on))
    if not off['settings']['no_signals'] or on['settings']['no_signals']:
        raise ValueError('Expected a no-signal control and a signals-enabled arm.')
    common = sorted(off_rows.keys() & on_rows.keys())
    valid = [key for key in common if usable(off_rows[key]) and usable(on_rows[key])]
    matched = [key for key in valid if off_rows[key]['prompt_sha256'] == on_rows[key]['prompt_sha256']]
    result = {
        'traffic': {'scheduled_control': len(off_rows), 'scheduled_signals': len(on_rows),
                    'same_request_identities': len(common), 'both_successful': len(valid),
                    'identical_prompt_pairs': len(matched)},
        'arms': {},
    }
    for name, summary, rows in (('no_signals', off, off_rows), ('park_signals', on, on_rows)):
        ttft = [rows[key]['ttft_ms'] for key in matched]
        result['arms'][name] = {
            'matched_mean_ttft_ms': statistics.mean(ttft) if ttft else None,
            'matched_median_ttft_ms': statistics.median(ttft) if ttft else None,
            'matched_p95_ttft_ms': quantile(ttft, .95) if ttft else None,
            'requests': summary['requests'],
            'signals': summary['signals'],
            'engine': summary['engine'],
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control', type=Path, required=True)
    p.add_argument('--signals', type=Path, required=True)
    p.add_argument('--interrupted', type=Path, help='Compare a third arm with synthetic starts and withdrawals')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = (compare_withdrawals(args.control, args.signals, args.interrupted)
              if args.interrupted else compare(args.control, args.signals))
    payload = json.dumps(result, indent=2)
    args.out.write_text(payload + '\n')
    print(payload)


def read_jsonl(path):
    with path.open() as log:
        return [json.loads(line) for line in log]


def typing_outcomes(path, signals, requests):
    log = read_jsonl(path.parent / 'controller.log')
    observations = {row['typing']['seq']: row['typing'] for row in log if 'typing' in row}
    proposals = defaultdict(list)
    cancellations = defaultdict(list)
    feedback = defaultdict(list)
    for row in log:
        for action in row.get('actions', []):
            if action['kind'] == 'prefetch':
                proposals[action['session_id']].append((row['at'], action))
            elif action['kind'] == 'cancel':
                cancellations[action['cancels_action_id']].append(action['action_id'])
        if 'feedback' in row:
            feedback[row['feedback']['action_id']].append((row['at'], row['feedback']['status']))
    outcomes = []
    for hint in (row for row in signals if row['kind'] == 'typing'):
        sid, at = hint['session_id'], hint['sent_at']
        state = observations[hint['seq']]
        tiers = [set(cache['tiers']) for cache in state['caches'] if cache['evictable']]
        if state['active']:
            eligibility = 'request_active'
        elif any('gpu' in tier for tier in tiers):
            eligibility = 'already_on_gpu'
        elif any(tier & {'cpu', 'ssd'} for tier in tiers):
            eligibility = 'off_gpu_replica'
        else:
            eligibility = 'no_evictable_replica'

        later_requests = [row for row in requests.values() if row['session_id'] == sid and row['sent_at'] > at]
        next_request = min(later_requests, key=lambda row: row['sent_at'], default=None)
        next_signal = min((row['sent_at'] for row in signals if row['session_id'] == sid
                           and row['sent_at'] > at and row['kind'] in ('away', 'typing', 'closed')), default=float('inf'))
        deadline = min(next_signal, next_request['sent_at'] if next_request else float('inf'))
        actions = []
        for issued, action in proposals[sid]:
            if at <= issued < deadline:
                events = feedback[action['action_id']]
                actions.append({'action_id': action['action_id'], 'source': action['source'],
                                'completed_before_deadline': any(t < deadline and status == 'completed' for t, status in events),
                                'feedback': [status for _, status in events],
                                'cancellation_feedback': [status for cancel in cancellations[action['action_id']]
                                                          for _, status in feedback[cancel]]})
        outcomes.append({
            'seq': hint['seq'], 'session_id': sid, 'synthetic': hint.get('synthetic', False),
            'eligibility': eligibility, 'issued': actions,
            'next_request_round': next_request['round_index'] if next_request else None,
            'completed_before_follow_up': bool(next_request and next_request['sent_at'] == deadline
                                               and any(a['completed_before_deadline'] for a in actions)),
        })
    return outcomes


def compare_withdrawals(control, original, interrupted):
    names = ('no_typing', 'original', 'interrupted')
    paths = (control, original, interrupted)
    runs = [read_run(path) for path in paths]
    check_workload([summary for summary, _ in runs])
    if any(summary['signals'].get('errors', 0) for summary, _ in runs):
        raise ValueError('A signal failed to reach the controller.')
    settings = [summary['settings'] for summary, _ in runs]
    if (any(s['no_signals'] for s in settings) or [s['no_typing'] for s in settings] != [True, False, False]
            or [bool(s.get('synthetic_withdrawals')) for s in settings] != [False, False, True]):
        raise ValueError('Expected typing disabled, original hints, and original hints plus withdrawals.')
    signals = [read_jsonl(path / 'signals.jsonl') for path in paths]
    if any(any(left['seq'] >= right['seq'] for left, right in zip(arm, arm[1:])) for arm in signals):
        raise ValueError('Signals were delivered out of source sequence in a replay arm.')
    for include_typing, arms in ((False, signals), (True, signals[1:])):
        streams = [[(s['session_id'], s['kind'], s['trace_time']) for s in arm
                    if not s.get('synthetic') and (include_typing or s['kind'] != 'typing')] for arm in arms]
        if any(stream != streams[0] for stream in streams[1:]):
            raise ValueError('The unchanged signals differ across arms.')

    request_sets = [requests for _, requests in runs]
    if any(requests.keys() != request_sets[0].keys() for requests in request_sets[1:]):
        raise ValueError('The requests sent differ across arms.')
    shared = [key for key in sorted(request_sets[0]) if all(usable(rows[key]) for rows in request_sets)]
    matched = [key for key in shared if len({rows[key]['prompt_sha256'] for rows in request_sets}) == 1]
    result = {'requests_per_arm': len(request_sets[0]), 'all_successful': len(shared),
              'identical_prompt_requests': len(matched), 'arms': {}}
    for name, path, (summary, rows), arm_signals in zip(names, paths, runs, signals):
        ttft = [rows[key]['ttft_ms'] for key in matched]
        scheduled_to_first_token = [rows[key]['late_ms'] + rows[key]['ttft_ms'] for key in matched]
        outcomes = typing_outcomes(path, arm_signals, rows)
        result['arms'][name] = {
            'matched_p50_ttft_ms': statistics.median(ttft) if ttft else None,
            'matched_p95_ttft_ms': quantile(ttft, .95) if ttft else None,
            'matched_p95_scheduled_to_first_token_ms': (quantile(scheduled_to_first_token, .95)
                                                         if scheduled_to_first_token else None),
            'engine': summary['engine'],
            'requests': summary['requests'],
            'sent_signals': summary['signals'],
            'typing_eligibility': dict(Counter(row['eligibility'] for row in outcomes)),
            'typing_outcomes': outcomes,
        }
    return result


if __name__ == '__main__':
    main()
