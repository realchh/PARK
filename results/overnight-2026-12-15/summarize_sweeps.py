"""Aggregate completed lead sweeps from the overnight results."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
SWEEPS = {
    'cpu_8k': [('lead-cpu-8k-fixed', 192)],
    'cpu_36k': [('lead-cpu-36k-retry', 132), ('lead-cpu-36k-final-repeat', 12)],
    'ssd_8k': [('lead-ssd-8k', 156)],
    'ssd_36k': [(f'lead-ssd-36k-fixed-{batch}', 56) for batch in range(3)],
}


def read_jsonl(path):
    with path.open() as log:
        return [json.loads(line) for line in log if line.endswith('\n')]


def acceptance_delays(path, sessions=None):
    actions = Counter()
    prefetch_times = {}
    delays = []
    for row in read_jsonl(path):
        for action in row.get('actions', []):
            if sessions is not None and action['session_id'] not in sessions:
                continue
            actions[action['kind']] += 1
            if action['kind'] == 'prefetch':
                prefetch_times[action['action_id']] = row['at']
        feedback = row.get('feedback', {})
        action_id = feedback.get('action_id')
        if feedback.get('status') == 'accepted' and action_id in prefetch_times:
            delays.append(1000 * (row['at'] - prefetch_times.pop(action_id)))
    return delays, actions


def summarize(paths, repetition_limits=None):
    valid = defaultdict(list)
    runs = []
    all_delays = []
    all_actions = Counter()
    for directory, expected in paths:
        path = ROOT / directory
        trials_file = path / 'lead-benchmark/trials.jsonl'
        trials = read_jsonl(trials_file) if trials_file.exists() else []
        limit = (repetition_limits or {}).get(directory)
        excluded = 0
        if limit is not None:
            selected = [row for row in trials if row['repetition'] < limit]
            excluded = len(trials) - len(selected)
            trials = selected
        for row in trials:
            if row['status'] == 'valid':
                valid[row['case'], row['offset_ms']].append(row)
        invalid = sum(row['status'] != 'valid' for row in trials)
        runs.append({'directory': directory, 'trials': len(trials), 'expected': expected,
                     'invalid': invalid, 'excluded_partial_repeat': excluded})
        if trials:
            sessions = {row['session_id'] for row in trials} if limit is not None else None
            delays, actions = acceptance_delays(path / 'controller.log', sessions)
            all_delays.extend(delays)
            all_actions.update(actions)

    groups = []
    for (case, offset_ms), rows in sorted(valid.items()):
        groups.append({
            'case': case,
            'offset_ms': offset_ms,
            'trials': len(rows),
            'gpu_ready': sum(row['gpu_ready_at_deadline'] for row in rows),
            'median_ttft_ms': median(row['ttft_ms'] for row in rows) if case != 'abandoned' else None,
            'median_observed_offset_ms': median(row['observed_offset_ms'] for row in rows),
            'mean_gpu_load_bytes': sum(row['metric_delta']['load_bytes'] for row in rows) / len(rows),
            'mean_disk_read_bytes': sum(row['metric_delta']['disk_read_bytes'] for row in rows) / len(rows),
            'prefetch_completed': sum(row['action_delta']['result_prefetch_completed'] for row in rows),
            'cancel_actions_completed': sum(row['action_delta']['result_cancel_completed'] for row in rows),
        })
    return {
        'complete': all(r['trials'] == r['expected'] and r['invalid'] == 0 for r in runs),
        'runs': runs,
        'issued_actions': dict(all_actions),
        'prefetch_acceptance_ms': {
            'samples': len(all_delays),
            'median': median(all_delays) if all_delays else None,
            'max': max(all_delays) if all_delays else None,
        },
        'groups': groups,
    }


if __name__ == '__main__':
    report = {name: summarize(paths, {'lead-cpu-36k-retry': 11}) for name, paths in SWEEPS.items()}
    report['ssd_36k_before_capability_fix'] = summarize([('lead-ssd-36k-batch-0', 56)])
    output = ROOT / 'lead-sweeps-summary.json'
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(output)
