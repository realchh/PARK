"""Measure live PARK prefetch with short leads and abandoned typing signals."""
import argparse
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import time
import uuid

from generate_requests import http_client
from verify_live_prefetch import TOKEN_COUNTERS, active_disk_jobs, cache, counters, request_json, stage_prefix, wait_for


def emit(args, session, kind, sequence):
    request_json(f'{args.controller}/events', {
        'seq': sequence, 'session_id': session, 'kind': kind,
        'category': 'lifecycle' if kind == 'closed' else 'activity', 'trace_time': 0,
    })


def lifecycle(args, session, request_id, kind, sequence):
    request_json(f'{args.controller}/engine/events', {
        'session_id': session, 'request_id': request_id, 'context_version': 0,
        'sequence': sequence, 'timestamp': time.monotonic(),
        'kind': kind, 'stream_id': 'lead-benchmark',
    })


def one_trial(args, post, row, seed):
    prefix = stage_prefix(args, row, seed=seed)
    session = row['session_id']
    metrics_url = f'{args.vllm}/metrics'
    status_url = f'{args.controller}/status'
    before = counters(metrics_url)
    status_before = request_json(status_url)['stats']
    rng = random.Random(f'suffix:{seed}')
    prompt = prefix + [rng.randrange(1000, 10000) for _ in range(256)]
    request_id = f'lead-{uuid.uuid4().hex}'
    started = time.monotonic()
    try:
        if row['case'] != 'no_signal':
            emit(args, session, 'typing', 0)
        due = started + row['offset_ms'] / 1000.0
        time.sleep(max(0, due - time.monotonic()))
        at_deadline = cache(args.controller, session)
        row['gpu_ready_at_deadline'] = (
            at_deadline is not None
            and at_deadline['cache_key'] == row['before_prefetch']['cache_key']
            and 'gpu' in at_deadline['tiers']
        )
        if row['case'] == 'abandoned':
            row['observed_offset_ms'] = (time.monotonic() - started) * 1000
            emit(args, session, 'away', 1)
        else:
            lifecycle(args, session, request_id, 'request_started', 0)
            try:
                row['observed_offset_ms'] = (time.monotonic() - started) * 1000
                reply = post({
                    'model': args.model, 'session_id': session, 'request_id': request_id,
                    'prompt': prompt, 'max_tokens': 16, 'min_tokens': 16, 'ignore_eos': True,
                    'temperature': 0, 'return_token_ids': True,
                })
            finally:
                lifecycle(args, session, request_id, 'request_finished', 1)
            row.update(ttft_ms=reply['ttft_ms'], latency_ms=reply['latency_ms'],
                       cached_tokens=reply['usage']['prompt_tokens_details']['cached_tokens'])
            if reply['usage']['completion_tokens'] != 16:
                raise RuntimeError('Foreground output length did not match the requested length.')
        settled = wait_for(lambda: request_json(status_url), lambda s: s['pending_actions'] == 0,
                           'PARK actions to finish or cancel', args.timeout)['stats']
        if args.source == 'ssd':
            wait_for(lambda: active_disk_jobs(metrics_url), lambda jobs: jobs == 0,
                     'asynchronous disk jobs to finish after the trial', args.timeout)
        after = counters(metrics_url)
        row['metric_delta'] = {key: after[key] - before[key] for key in before}
        row['action_delta'] = {
            key: settled.get(key, 0) - status_before.get(key, 0)
            for key in ('issued_prefetch', 'result_prefetch_completed', 'result_prefetch_rejected',
                        'issued_cancel', 'result_cancel_completed', 'result_cancel_rejected')
        }
        offered = row['metric_delta']['prompt_tokens']
        if row['case'] == 'no_signal':
            if offered != len(prompt) or row['action_delta']['issued_prefetch'] != 0:
                raise RuntimeError('Unexpected prefetch traffic in the no-signal control.')
            if row['metric_delta'][TOKEN_COUNTERS[args.source]] <= 0:
                raise RuntimeError('The control request did not restore from the staged tier.')
        elif row['case'] == 'lead':
            if not len(prompt) <= offered <= len(prompt) + args.prefix_tokens + 1:
                raise RuntimeError('Unexpected prompt traffic in the lead-time trial.')
        elif not 0 <= offered <= args.prefix_tokens + 1:
            raise RuntimeError('Unexpected foreground traffic in the abandoned-signal trial.')
    finally:
        emit(args, session, 'closed', 2)
        wait_for(lambda: request_json(status_url), lambda s: s['pending_actions'] == 0,
                 'PARK session cleanup', args.timeout)


def summarize(rows, settings):
    groups = []
    for case, offset in dict.fromkeys((row['case'], row['offset_ms']) for row in rows):
        valid = [row for row in rows if (row['case'], row['offset_ms']) == (case, offset)
                 and row['status'] == 'valid']
        group = {'case': case, 'offset_ms': offset, 'trials': len(valid)}
        if valid:
            group.update(
                gpu_ready=sum(row['gpu_ready_at_deadline'] for row in valid),
                median_ttft_ms=statistics.median(row['ttft_ms'] for row in valid) if case != 'abandoned' else None,
                total_load_bytes=sum(row['metric_delta']['load_bytes'] for row in valid),
                total_disk_read_bytes=sum(row['metric_delta']['disk_read_bytes'] for row in valid),
                prefetch_completed=sum(row['action_delta']['result_prefetch_completed'] for row in valid),
                cancellations=sum(row['action_delta']['result_cancel_completed'] for row in valid),
            )
        groups.append(group)
    return {'settings': settings, 'groups': groups,
            'invalid_trials': sum(row['status'] != 'valid' for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('controller', 'adapter', 'vllm', 'model'):
        parser.add_argument(f'--{name}', required=True)
    parser.add_argument('--prefix-tokens', type=int, required=True)
    parser.add_argument('--fill-tokens', type=int, required=True)
    parser.add_argument('--source', choices=TOKEN_COUNTERS, default='cpu')
    parser.add_argument('--leads-ms', type=float, nargs='+', default=(0, 500, 1500, 3000))
    parser.add_argument('--abandon-ms', type=float, nargs='+', default=(100, 3000))
    parser.add_argument('--abandon-only', action='store_true', help='Repeat the withdrawal cases without demand trials')
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--first-repetition', type=int, default=0, help='Repetition index to start with when resuming a sweep')
    parser.add_argument('--seed', type=int, default=0, help='First seed for synthetic prompts in this run')
    parser.add_argument('--disk-dir', type=Path, help='Filesystem cache directory to check before each trial')
    parser.add_argument('--min-disk-free-mib', type=int, default=0)
    parser.add_argument('--timeout', type=float, default=25)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if (args.repeats <= 0 or args.first_repetition < 0 or args.prefix_tokens <= 0
            or args.prefix_tokens + 272 > args.fill_tokens + 1
            or any(not math.isfinite(x) or x < 0 for x in (*args.leads_ms, *args.abandon_ms))):
        parser.error('Use nonnegative delays, positive repetitions, and a prefix that fits with the suffix.')
    if args.min_disk_free_mib < 0 or (args.min_disk_free_mib and args.disk_dir is None):
        parser.error('A positive minimum disk reserve requires --disk-dir.')
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings['calibration'] = request_json(f'{args.controller}/status')
    cases = [] if args.abandon_only else [('no_signal', max(args.leads_ms))]
    if not args.abandon_only:
        cases += [('lead', delay) for delay in args.leads_ms]
    cases += [('abandoned', delay) for delay in args.abandon_ms]
    post = http_client(f'{args.vllm}/v1/completions', stream=True)
    args.out.mkdir()
    rows = []
    summary_path = args.out / 'summary.json'
    with (args.out / 'trials.jsonl').open('w', buffering=1) as log:
        for repetition in range(args.first_repetition, args.first_repetition + args.repeats):
            order = cases if repetition % 2 == 0 else reversed(cases)
            for case, offset in order:
                if args.disk_dir is not None and shutil.disk_usage(args.disk_dir).free < args.min_disk_free_mib * 2**20:
                    raise SystemExit(f'Filesystem reserve reached. Split the remaining trials into a fresh run. See {args.out}.')
                row = {'case': case, 'offset_ms': offset, 'repetition': repetition}
                try:
                    one_trial(args, post, row, args.seed + len(rows))
                except (KeyError, RuntimeError, ValueError, OSError) as exc:
                    row.update(status='invalid', error=str(exc))
                else:
                    row['status'] = 'valid'
                rows.append(row)
                log.write(json.dumps(row) + '\n')
                summary_path.write_text(json.dumps(summarize(rows, settings), indent=2) + '\n')
                print(f'{case} at {offset:g} ms: {row.get("error", row.get("ttft_ms", row.get("action_delta")))}', flush=True)
    summary = summarize(rows, settings)
    if summary['invalid_trials']:
        raise SystemExit(f'{summary["invalid_trials"]} invalid trials. See {args.out}.')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
