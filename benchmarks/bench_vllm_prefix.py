#!/usr/bin/env python3
"""Check stock vLLM prefix reuse and streamed TTFT with one request pair."""

import argparse
import json
import math
from pathlib import Path

from generate_requests import History, http_client


OUTPUT_TOKENS = 8
MAX_CONTEXT = 16384
MODEL = 'Qwen/Qwen2.5-Coder-7B'


def complete(url, model, prompt, session, timeout):
    body = dict(model=model, prompt=prompt, user=session, temperature=0,
                min_tokens=OUTPUT_TOKENS, max_tokens=OUTPUT_TOKENS, ignore_eos=True,
                return_token_ids=True)
    reply = http_client(url, timeout, stream=True)(body)
    usage = reply['usage']
    if usage['completion_tokens'] != OUTPUT_TOKENS:
        raise ValueError(f'Unexpected output length: {usage}')
    details = usage.get('prompt_tokens_details') or {}
    return dict(prompt_tokens=len(prompt), completion_tokens=OUTPUT_TOKENS,
                cached_tokens=details.get('cached_tokens'), ttft_ms=reply['ttft_ms'],
                elapsed_ms=reply['latency_ms'])


def measure_pair(url, model, prefix_tokens, seed, timeout):
    session = f'park-stock-smoke-{seed}'
    prefix = History(session, seed).fresh(prefix_tokens)
    cold = complete(url, model, prefix + [1000], session, timeout)
    warm = complete(url, model, prefix + [1001], session, timeout)
    warm_hits = warm['cached_tokens']
    passed = (cold['cached_tokens'] in (None, 0) and isinstance(warm_hits, int)
              and 0 < warm_hits <= prefix_tokens)
    return dict(passed=passed, url=url, model=model, seed=seed, session=session,
                shared_prefix_tokens=prefix_tokens, cold=cold, warm=warm)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000/v1/completions')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--prefix-tokens', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=0, help='Use a fresh seed for a server with cached requests.')
    parser.add_argument('--timeout', type=float, default=60)
    parser.add_argument('--output', type=Path, help='Write a JSON report to a new file.')
    args = parser.parse_args(argv)
    if not 0 < args.prefix_tokens <= MAX_CONTEXT - OUTPUT_TOKENS - 1:
        parser.error(f'Shared prefix plus suffix and output must fit within {MAX_CONTEXT} tokens.')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('Timeout must be positive and finite.')
    if args.output is not None and args.output.exists():
        parser.error('Choose a new output file.')

    try:
        report = measure_pair(args.url, args.model, args.prefix_tokens, args.seed, args.timeout)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'vLLM prefix check stopped: {exc}\n')

    result = json.dumps(report, indent=2) + '\n'
    if args.output is not None:
        with args.output.open('x') as out:
            out.write(result)
    print(result, end='')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
