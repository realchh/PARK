"""Compare two live trace runs on foreground requests with identical token prompts."""
import argparse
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


def compare(control, signal):
    off, off_rows = read_run(control)
    on, on_rows = read_run(signal)
    fields = ('events', 'model', 'start', 'hours', 'speed', 'sessions', 'seed', 'cap', 'keep_long', 'delay_ms', 'stream')
    if any(off['settings'].get(key) != on['settings'].get(key) for key in fields):
        raise ValueError('The trace workload settings differ across arms.')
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
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = compare(args.control, args.signals)
    payload = json.dumps(result, indent=2)
    args.out.write_text(payload + '\n')
    print(payload)


if __name__ == '__main__':
    main()
