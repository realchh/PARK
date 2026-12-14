"""Verify one PARK CPU prefetch on an isolated vLLM instance started by run_live.sh."""
import argparse
import json
from pathlib import Path
import random
import time
import urllib.request
import uuid

from prometheus_client.parser import text_string_to_metric_families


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


def counters(url):
    result = {'prompt_tokens': None, 'host_cached_tokens': None, 'device_cached_tokens': None, 'load_bytes': 0}
    for family in text_string_to_metric_families(get(url).decode()):
        for sample in family.samples:
            if sample.name == 'vllm:prompt_tokens_total':
                key = 'prompt_tokens'
            elif sample.name == 'vllm:prompt_tokens_cached_by_source_total':
                source = sample.labels.get('source')
                if source not in ('host', 'device'):
                    continue
                key = f'{source}_cached_tokens'
            elif sample.name == 'vllm:kv_offload_load_bytes_total':
                key = 'load_bytes'
            else:
                continue
            result[key] = (result[key] or 0) + int(sample.value)
    if None in result.values():
        raise RuntimeError('vLLM is missing prompt-token or per-tier cache-hit counters.')
    return result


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
    report.update(session_id=session, prefix_tokens=args.prefix_tokens)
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
    primed = wait_for(
        lambda: cache(args.controller, session),
        lambda c: c and c['tokens'] == args.prefix_tokens and {'cpu', 'gpu'} <= set(c['tiers']),
        'the same full prefix on GPU and CPU', args.timeout,
    )
    report['primed'] = primed

    for attempt in range(3):
        filler = [rng.randrange(1000, 10000) for _ in range(args.fill_tokens)]
        completion(args.vllm, f'{session}-fill-{attempt}', filler)
        try:
            cold = wait_for(
                lambda: cache(args.controller, session),
                lambda c: c and c['cache_key'] == primed['cache_key'] and c['tiers'] == ['cpu'],
                'GPU eviction with the CPU replica intact', 2,
            )
            break
        except RuntimeError:
            if attempt == 2:
                raise
    report['before_prefetch'] = cold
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
            and sum(m[key] - before[key] for key in ('host_cached_tokens', 'device_cached_tokens')) >= cold['tokens']
        ),
        'vLLM prompt, tier-hit, and transfer counters', args.timeout,
    )
    delta = {key: after[key] - before[key] for key in before}
    report.update(metrics_after=after, metric_delta=delta)
    if delta['prompt_tokens'] != args.prefix_tokens + 1:
        raise RuntimeError('The metrics window must contain only the prefetch warmup request.')
    host_tokens = delta['host_cached_tokens']
    device_tokens = delta['device_cached_tokens']
    bytes_per_token = cold['size_bytes'] // cold['tokens']
    if (host_tokens <= 0 or device_tokens < 0 or host_tokens + device_tokens != cold['tokens']
            or delta['load_bytes'] < host_tokens * bytes_per_token):
        raise RuntimeError('vLLM did not account for every reused token and all CPU load bytes.')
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
    print(f"Verified CPU prefetch: {report['metric_delta']} ({args.out})")


if __name__ == '__main__':
    main()
