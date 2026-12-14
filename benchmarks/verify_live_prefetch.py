"""Verify a PARK prefetch from an isolated vLLM offload tier."""
import argparse
import json
from pathlib import Path
import random
import time
import urllib.request
import uuid

from prometheus_client.parser import text_string_to_metric_families


TOKEN_COUNTERS = {'cpu': 'host_cached_tokens', 'ssd': 'disk_cached_tokens'}


def get(url, body=None):
    if body is not None:
        request = urllib.request.Request(
            url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'},
        )
    else:
        request = urllib.request.Request(url)
    with urllib.request.urlopen(request, timeout=90 if body is not None else 5) as response:
        return response.read()


def request_json(url, body=None):
    return json.loads(get(url, body))


def samples(url):
    for family in text_string_to_metric_families(get(url).decode()):
        yield from family.samples


def counters(url):
    result = {
        'prompt_tokens': None, 'host_cached_tokens': None, 'disk_cached_tokens': None,
        'device_cached_tokens': None, 'load_bytes': 0, 'store_bytes': 0,
        'disk_read_bytes': 0, 'disk_write_bytes': 0,
    }
    for sample in samples(url):
        if sample.name == 'vllm:prompt_tokens_total':
            key = 'prompt_tokens'
        elif sample.name == 'vllm:prompt_tokens_cached_by_source_total':
            source = sample.labels.get('source')
            if source not in ('host', 'disk', 'device'):
                continue
            key = f'{source}_cached_tokens'
        elif sample.name == 'vllm:kv_offload_load_bytes_total':
            key = 'load_bytes'
        elif sample.name == 'vllm:kv_offload_store_bytes_total':
            key = 'store_bytes'
        elif (sample.name == 'vllm:kv_offload_tiering_read_bytes_total'
              and sample.labels.get('tier', '').endswith(':fs')):
            key = 'disk_read_bytes'
        elif (sample.name == 'vllm:kv_offload_tiering_write_bytes_total'
              and sample.labels.get('tier', '').endswith(':fs')):
            key = 'disk_write_bytes'
        else:
            continue
        result[key] = (result[key] or 0) + int(sample.value)
    if None in result.values():
        raise RuntimeError('vLLM is missing prompt-token or per-tier cache-hit counters.')
    return result


def active_disk_jobs(url):
    names = {'vllm:kv_offload_tiering_active_cascade_jobs', 'vllm:kv_offload_tiering_active_promotion_jobs'}
    jobs = [sample.value for sample in samples(url)
            if sample.name in names and sample.labels.get('tier', '').endswith(':fs')]
    if not jobs:
        raise RuntimeError('vLLM is missing filesystem-tier job gauges.')
    return sum(jobs)


def validate_restore(delta, source, prefix_tokens, bytes_per_token):
    tokens = delta[TOKEN_COUNTERS[source]]
    other_tier = 'disk_cached_tokens' if source == 'cpu' else 'host_cached_tokens'
    expected_bytes = tokens * bytes_per_token
    disk_read_bytes = delta['disk_read_bytes']
    if (tokens <= 0 or delta[other_tier] != 0 or delta['device_cached_tokens'] < 0
            or tokens + delta['device_cached_tokens'] != prefix_tokens
            or delta['load_bytes'] < expected_bytes
            or (source == 'ssd' and disk_read_bytes < expected_bytes)
            or (source == 'cpu' and disk_read_bytes != 0)):
        raise RuntimeError(f'vLLM metrics do not confirm the expected {source} restore: {delta}')


def wait_for(read, predicate, description, timeout):
    deadline = time.monotonic() + timeout
    while True:
        value = read()
        if predicate(value):
            return value
        if time.monotonic() >= deadline:
            raise RuntimeError(f'Timed out waiting for {description}. Last observation: {value!r}')
        time.sleep(0.1)


def stage_prefix(args, report, *, seed=0):
    model = args.model
    session = f'park-verify-{uuid.uuid4().hex}'
    report.update(session_id=session, prefix_tokens=args.prefix_tokens, source=args.source)
    rng = random.Random(seed)

    def completion(url, session_id, prompt):
        return request_json(f'{url}/v1/completions', {
            'model': model, 'session_id': session_id,
            'prompt': prompt,
            'max_tokens': 1, 'min_tokens': 1, 'ignore_eos': True, 'temperature': 0,
            'return_token_ids': True,
        })

    prompt = [rng.randrange(1000, 10000) for _ in range(args.prefix_tokens)]
    prime = completion(args.adapter, session, prompt)
    if prime['usage']['prompt_tokens'] != args.prefix_tokens:
        raise RuntimeError('vLLM did not process the full priming prompt.')
    expected_tiers = {'cpu', 'gpu', args.source}
    primed = wait_for(
        lambda: cache(args.controller, session),
        lambda c: c and c['tokens'] == args.prefix_tokens and expected_tiers <= set(c['tiers']),
        f'the same full prefix on {", ".join(sorted(expected_tiers))}', args.timeout,
    )
    report['primed'] = primed

    for attempt in range(3):
        filler = [rng.randrange(1000, 10000) for _ in range(args.fill_tokens)]
        completion(args.vllm, f'{session}-fill-{attempt}', filler)
        try:
            cold = wait_for(
                lambda: cache(args.controller, session),
                lambda c: c and c['cache_key'] == primed['cache_key'] and c['tiers'] == [args.source],
                f'only the complete {args.source} replica', 3,
            )
            break
        except RuntimeError:
            if attempt == 2:
                raise
    report['before_prefetch'] = cold
    if args.source == 'ssd':
        wait_for(lambda: active_disk_jobs(f'{args.vllm}/metrics'), lambda jobs: jobs == 0,
                 'filesystem writes and promotions to drain', args.timeout)
    return prompt


def cache(controller_url, session_id):
    entries = request_json(f'{controller_url}/engine/snapshot')['caches']
    return next((entry for entry in entries if entry['session_id'] == session_id), None)


def verify_prefetch(args, report):
    session = report['session_id']
    cold = report['before_prefetch']
    status_url = f'{args.controller}/status'
    metrics_url = f'{args.vllm}/metrics'
    stats = request_json(status_url)['stats']
    before = counters(metrics_url)
    report['metrics_before'] = before
    started = time.monotonic()
    request_json(f'{args.controller}/events', {
        'seq': 0, 'session_id': session, 'kind': 'typing', 'category': 'activity', 'trace_time': 0,
    })

    expected = stats.get('result_prefetch_completed', 0) + 1
    completed = wait_for(
        lambda: request_json(status_url)['stats'],
        lambda current: current.get('result_prefetch_completed', 0) >= expected,
        'PARK prefetch completion', args.timeout,
    )
    report['completion_ms'] = (time.monotonic() - started) * 1000
    report['controller_stats_after'] = completed
    report['after_prefetch'] = cache(args.controller, session)
    if (completed['result_prefetch_completed'] != expected or not report['after_prefetch']
            or report['after_prefetch']['cache_key'] != cold['cache_key']
            or 'gpu' not in report['after_prefetch']['tiers']):
        raise RuntimeError('PARK failed to complete exactly one prefetch for the primed prefix.')

    after = wait_for(
        lambda: counters(metrics_url),
        lambda m: (
            m['prompt_tokens'] - before['prompt_tokens'] >= args.prefix_tokens + 1
            and m['load_bytes'] > before['load_bytes']
            and (args.source != 'ssd' or m['disk_read_bytes'] > before['disk_read_bytes'])
            and sum(m[key] - before[key] for key in (
                TOKEN_COUNTERS[args.source], 'device_cached_tokens',
            )) >= cold['tokens']
        ),
        'vLLM prompt, tier-hit, and transfer counters', args.timeout,
    )
    delta = {key: after[key] - before[key] for key in before}
    report.update(metrics_after=after, metric_delta=delta)
    if delta['prompt_tokens'] != args.prefix_tokens + 1:
        raise RuntimeError('The metrics window must contain only the prefetch warmup request.')
    validate_restore(delta, args.source, cold['tokens'], cold['size_bytes'] // cold['tokens'])
    return started


def verify(args, report):
    report['controller'] = request_json(f'{args.controller}/status')
    stage_prefix(args, report)
    verify_prefetch(args, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('controller', 'adapter', 'vllm', 'model'):
        parser.add_argument(f'--{name}', required=True)
    parser.add_argument('--prefix-tokens', type=int, required=True)
    parser.add_argument('--source', choices=TOKEN_COUNTERS, default='cpu')
    parser.add_argument('--fill-tokens', type=int, required=True)
    parser.add_argument('--timeout', type=float, default=25)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.prefix_tokens < args.fill_tokens or args.timeout <= 0:
        parser.error('The fill prompt must be longer than the positive prefetch prefix, with a positive timeout.')
    report = {}
    try:
        verify(args, report)
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        report.update(status='failed', error=str(exc))
    else:
        report['status'] = 'verified'
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    if report['status'] != 'verified':
        raise SystemExit(f"Prefetch verification failed: {report['error']} ({args.out})")
    print(f"Verified {args.source.upper()} prefetch: {report['metric_delta']} ({args.out})")


if __name__ == '__main__':
    main()
