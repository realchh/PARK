"""Confirm that PARK foreground pressure evicts a backed GPU prefix before admission."""
import argparse
import json
from pathlib import Path
import random
import uuid

from verify_live_prefetch import cache, request_json, wait_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--controller', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(11)
    victim = f'hook-victim-{uuid.uuid4().hex}'
    demand = f'hook-demand-{uuid.uuid4().hex}'
    report = {'victim': victim, 'demand': demand}

    def complete(session, tokens, stream=False):
        body = {
            'model': args.model, 'session_id': session,
            'prompt': [rng.randrange(1000, 10000) for _ in range(tokens)],
            'max_tokens': 1, 'temperature': 0, 'return_token_ids': True,
        }
        if stream:
            from generate_requests import http_client
            return http_client(f'{args.adapter}/v1/completions', stream=True)(body)
        return request_json(f'{args.adapter}/v1/completions', body)

    try:
        complete(victim, 1024)
        before = wait_for(lambda: cache(args.controller, victim),
                          lambda c: c and {'cpu', 'gpu'} <= set(c['tiers']),
                          'the victim with a complete CPU backing copy', 15)
        initial = request_json(f'{args.controller}/status')['stats']
        report['victim_before'] = before
        reply = complete(demand, 1536, stream=True)
        report['foreground_ttft_ms'] = reply['ttft_ms']
        report['controller_stats'] = wait_for(
            lambda: request_json(f'{args.controller}/status')['stats'],
            lambda stats: stats.get('result_demote_completed', 0) > initial.get('result_demote_completed', 0),
            'PARK demotion acknowledgement', 15,
        )
        after = cache(args.controller, victim)
        report['victim_after'] = after
        if (not after or after['cache_key'] != before['cache_key'] or after['tiers'] != ['cpu']
                or reply['usage']['prompt_tokens'] != 1536 or reply['usage']['completion_tokens'] != 1):
            raise RuntimeError('Expected the same victim prefix on CPU and a complete foreground stream.')
        report['status'] = 'verified'
    except (KeyError, RuntimeError, ValueError, OSError) as exc:
        report.update(status='failed', error=str(exc))
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    if report['status'] != 'verified':
        raise SystemExit(f"Hook verification failed: {report['error']}")
    print(f'Verified pre-admission GPU eviction and streamed foreground completion ({args.out})')


if __name__ == '__main__':
    main()
