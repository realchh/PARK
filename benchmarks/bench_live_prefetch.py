"""Compare on-demand offload restore with typing-triggered PARK prefetch."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time

from generate_requests import http_client
from verify_live_prefetch import (
    TOKEN_COUNTERS, counters, request_json, stage_prefix, validate_restore, verify_prefetch, wait_for,
)


ARMS = ('on_demand', 'prefetched')


def close_session(controller, session_id):
    request_json(f'{controller}/events', {
        'seq': 1, 'session_id': session_id, 'kind': 'closed', 'category': 'lifecycle', 'trace_time': 0,
    })


def trial(args, arm, seed, record, post):
    prefix = stage_prefix(args, record, seed=seed)
    session = record['session_id']
    metrics = f'{args.vllm}/metrics'
    rng = random.Random(f'continuation:{seed}')
    prompt = prefix + [rng.randrange(1000, 10000) for _ in range(args.suffix_tokens)]
    try:
        if arm == 'prefetched':
            start = verify_prefetch(args, record)
        else:
            start = time.monotonic()
        request_at = start + args.lead_ms / 1000
        if time.monotonic() > request_at:
            raise RuntimeError('Prefetch was not verified before the scheduled foreground request.')
        time.sleep(max(0.0, request_at - time.monotonic()))
        before = counters(metrics)
        record['request_lead_ms'] = (time.monotonic() - start) * 1000
        reply = post({
            'model': args.model, 'session_id': session, 'prompt': prompt,
            'max_tokens': args.output_tokens, 'min_tokens': args.output_tokens,
            'ignore_eos': True, 'temperature': 0, 'return_token_ids': True,
        })
        record['ttft_ms'] = reply['ttft_ms']
        record['latency_ms'] = reply['latency_ms']
        record['output_tokens'] = reply['usage']['completion_tokens']
        record['cached_tokens'] = reply['usage']['prompt_tokens_details']['cached_tokens']
        after = wait_for(
            lambda: counters(metrics),
            lambda m: (
                m['prompt_tokens'] - before['prompt_tokens'] >= len(prompt)
                and (arm != 'on_demand' or args.source != 'ssd' or m['disk_read_bytes'] > before['disk_read_bytes'])
            ),
            'foreground prompt and cache metrics', args.timeout,
        )
        delta = {key: after[key] - before[key] for key in before}
        record['foreground_metric_delta'] = delta
        if (delta['prompt_tokens'] != len(prompt)
                or record['cached_tokens'] != args.prefix_tokens
                or record['output_tokens'] != args.output_tokens):
            raise RuntimeError('Foreground metrics did not account for exactly the intended request and prefix.')
        if arm == 'on_demand':
            cold = record['before_prefetch']
            validate_restore(delta, args.source, cold['tokens'], cold['size_bytes'] // cold['tokens'])
        elif (delta['device_cached_tokens'] != args.prefix_tokens
              or any(delta[key] for key in ('host_cached_tokens', 'disk_cached_tokens', 'load_bytes', 'disk_read_bytes'))):
            raise RuntimeError('Prefetched foreground request was not served from GPU cache.')
    finally:
        close_session(args.controller, session)


def summarize(rows, settings):
    result = {'settings': settings, 'arms': {}}
    pairs = {}
    for row in rows:
        if not row['warmup'] and row['status'] == 'valid':
            pairs.setdefault(row['pair'], {})[row['arm']] = row
    complete = [pair for pair in pairs.values() if all(arm in pair for arm in ARMS)]
    result['valid_pairs'] = len(complete)
    result['invalid_trials'] = sum(row['status'] != 'valid' for row in rows)
    for arm in ARMS:
        observations = [pair[arm] for pair in complete]
        if observations:
            result['arms'][arm] = {
                'mean_ttft_ms': statistics.mean(row['ttft_ms'] for row in observations),
                'median_ttft_ms': statistics.median(row['ttft_ms'] for row in observations),
                'median_latency_ms': statistics.median(row['latency_ms'] for row in observations),
                'foreground_load_bytes': sum(row['foreground_metric_delta']['load_bytes'] for row in observations),
                'prefetch_load_bytes': sum(row.get('metric_delta', {}).get('load_bytes', 0) for row in observations),
                'foreground_disk_read_bytes': sum(row['foreground_metric_delta']['disk_read_bytes'] for row in observations),
                'prefetch_disk_read_bytes': sum(row.get('metric_delta', {}).get('disk_read_bytes', 0) for row in observations),
            }
    if complete:
        result['mean_paired_ttft_saving_ms'] = statistics.mean(
            pair['on_demand']['ttft_ms'] - pair['prefetched']['ttft_ms'] for pair in complete
        )
        result['median_signal_to_verified_prefetch_ms'] = statistics.median(
            pair['prefetched']['completion_ms'] for pair in complete
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('controller', 'adapter', 'vllm', 'model'):
        parser.add_argument(f'--{name}', required=True)
    parser.add_argument('--prefix-tokens', type=int, required=True)
    parser.add_argument('--source', choices=TOKEN_COUNTERS, default='cpu')
    parser.add_argument('--fill-tokens', type=int, required=True)
    parser.add_argument('--pairs', type=int, default=8)
    parser.add_argument('--warmup-pairs', type=int, default=1)
    parser.add_argument('--lead-ms', type=float, default=1500)
    parser.add_argument('--suffix-tokens', type=int, default=256)
    parser.add_argument('--output-tokens', type=int, default=16)
    parser.add_argument('--timeout', type=float, default=25)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if (args.pairs <= 0 or args.warmup_pairs < 0 or args.lead_ms <= 0 or args.timeout <= 0
            or args.prefix_tokens <= 0 or args.suffix_tokens <= 0 or args.output_tokens <= 0
            or args.prefix_tokens + args.suffix_tokens + args.output_tokens > args.fill_tokens + 1):
        parser.error('Counts and timing must be positive, and each request must fit the model context.')

    args.out.mkdir()
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings['calibration'] = request_json(f'{args.controller}/status')
    post = http_client(f'{args.vllm}/v1/completions', stream=True)
    rows = []
    summary_file = args.out / 'summary.json'
    with (args.out / 'trials.jsonl').open('w', buffering=1) as log:
        for pair in range(args.warmup_pairs + args.pairs):
            arm_order = ARMS if pair % 2 == 0 else reversed(ARMS)
            for arm in arm_order:
                warmup = pair < args.warmup_pairs
                row = {'pair': pair, 'arm': arm, 'warmup': warmup}
                try:
                    trial(args, arm, pair * 2 + ARMS.index(arm), row, post)
                except (ValueError, RuntimeError, KeyError, OSError) as exc:
                    row.update(status='invalid', error=str(exc))
                else:
                    row['status'] = 'valid'
                log.write(json.dumps(row) + '\n')
                rows.append(row)
                result = row.get('error', f"{row.get('ttft_ms', 0):.1f} ms TTFT")
                print(f"pair={pair} {arm} {'warmup' if warmup else 'measured'}: {result}", flush=True)
                summary_file.write_text(json.dumps(summarize(rows, settings), indent=2) + '\n')
    summary = summarize(rows, settings)
    if summary['valid_pairs'] != args.pairs:
        raise SystemExit(f"Only {summary['valid_pairs']} of {args.pairs} measured pairs were valid. See {args.out}.")
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
