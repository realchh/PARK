#!/usr/bin/env python3
"""Serve the pinned checkpoint and collect repeated cold/warm prefix timings."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from itertools import cycle
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from urllib.request import urlopen

from bench_vllm_prefix import MAX_CONTEXT, MODEL, OUTPUT_TOKENS, measure_pair
from characterize import quantile
from characterize_demotion import save_csv, save_json


REVISION = '0396a76181e127dfc13e5c5ec48a8cee09938b02'
DEFAULT_LENGTHS = (1024, 4096, 8192, 16368)
DEFAULT_SNAPSHOT = (Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B'
                    / 'snapshots' / REVISION)


def wait_for_server(server, base_url, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f'vLLM exited with status {server.returncode}.')
        try:
            with urlopen(base_url + '/version', timeout=2) as response:
                return json.load(response)['version']
        except OSError:
            time.sleep(1)
    raise TimeoutError('Timed out waiting for the vLLM API to start.')


def stop_server(server):
    if server.poll() is None:
        server.terminate()
    try:
        server.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait()


def summarize(rows):
    summary = []
    for length, pairs in sorted(rows.items()):
        valid = [pair for pair in pairs if pair['passed']]
        summary.append(dict(
            prefix_tokens=length, pairs=len(pairs), valid_pairs=len(valid),
            full_hit_pairs=sum(p['warm']['cached_tokens'] == length for p in pairs),
            **{f'{kind}_ttft_p{p}_ms': quantile([r[kind]['ttft_ms'] for r in valid], p / 100) if valid else None
               for kind in ('cold', 'warm') for p in (50, 95)}))
    return summary


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--vllm-python', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument('--gpu-index', type=int, default=0)
    parser.add_argument('--gpu-uuid', help='Expected GPU UUID, verified before loading weights.')
    parser.add_argument('--nvml-dir', type=Path, help='Optional directory with a matching libnvidia-ml.so.1.')
    parser.add_argument('--port', type=int, default=18080)
    parser.add_argument('--prefix-lengths', nargs='+', type=int, default=DEFAULT_LENGTHS)
    parser.add_argument('--duration-hours', type=float, default=2)
    parser.add_argument('--output', type=Path, required=True, help='New directory for results and progress.')
    args = parser.parse_args(argv)
    if not math.isfinite(args.duration_hours) or args.duration_hours <= 0:
        parser.error('Duration must be positive and finite.')
    if (len(set(args.prefix_lengths)) != len(args.prefix_lengths) or
            any(n < 16 or n + 1 + OUTPUT_TOKENS > MAX_CONTEXT for n in args.prefix_lengths)):
        parser.error('Use distinct prefixes of at least 16 tokens that fit with the suffix and output.')
    if not args.vllm_python.is_file() or not (args.snapshot / 'config.json').is_file():
        parser.error('Provide a vLLM Python executable and a local model snapshot.')
    if args.nvml_dir and not (args.nvml_dir / 'libnvidia-ml.so.1').is_file():
        parser.error('The NVML directory must contain libnvidia-ml.so.1.')
    if args.gpu_index < 0 or not 1 <= args.port <= 65535:
        parser.error('Use a nonnegative GPU index and a TCP port between 1 and 65535.')
    with socket.socket() as port_check:
        port_check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port_check.bind(('127.0.0.1', args.port))
    if args.output.exists():
        parser.error('Choose a new output directory.')
    args.output.mkdir(parents=True)
    signal.signal(signal.SIGTERM, interrupt)
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(args.gpu_index),
               HF_HUB_OFFLINE='1', VLLM_NO_USAGE_STATS='1', OMP_NUM_THREADS='2')
    if args.nvml_dir:
        env['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, (str(args.nvml_dir.absolute()),
                                                              env.get('LD_LIBRARY_PATH'))))
    cmd = [str(args.vllm_python.absolute()), '-m', 'vllm.entrypoints.cli.main', 'serve',
           str(args.snapshot.absolute()), '--served-model-name', MODEL, '--host', '127.0.0.1',
           '--port', str(args.port), '--enable-prefix-caching', '--enable-prompt-tokens-details',
           '--max-model-len', str(MAX_CONTEXT), '--max-num-seqs', '2', '--max-num-batched-tokens', '8192',
           '--dtype', 'float16', '--gpu-memory-utilization', '0.5', '--enforce-eager']
    base_url = f'http://127.0.0.1:{args.port}'
    url = base_url + '/v1/completions'
    counts = Counter()
    rows = {length: [] for length in args.prefix_lengths}
    started = time.monotonic()
    measured_at = None
    server = None
    error = None

    def progress(status):
        state = dict(status=status, pid=os.getpid(), elapsed_seconds=round(time.monotonic() - started, 1),
                     measurement_seconds=round(time.monotonic() - measured_at, 1) if measured_at else 0,
                     duration_seconds=args.duration_hours * 3600, pairs=sum(counts.values()),
                     pairs_by_length=counts, updated_utc=datetime.now(timezone.utc).isoformat(), error=error)
        temporary = args.output / '.progress.json.tmp'
        save_json(temporary, state)
        temporary.replace(args.output / 'progress.json')
        print(json.dumps(state), flush=True)

    progress('starting')
    status, exit_code = 'failed', 1
    try:
        gpu = json.loads(subprocess.check_output([
            cmd[0], '-c', 'import json, torch; g = torch.cuda.get_device_properties(0); '
            'print(json.dumps(dict(name=g.name, uuid=str(g.uuid), torch=torch.__version__, '
            'cuda=torch.version.cuda)))'], env=env, timeout=45))
        if args.gpu_uuid and gpu['uuid'].removeprefix('GPU-') != args.gpu_uuid.removeprefix('GPU-'):
            raise ValueError(f'CUDA device {args.gpu_index} is {gpu}, expected {args.gpu_uuid}.')
        with (args.output / 'server.log').open('w') as log:
            server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, start_new_session=True)
        version = wait_for_server(server, base_url)
        save_json(args.output / 'metadata.json', dict(
            vllm=version, gpu=gpu, server_command=cmd, snapshot=args.snapshot.name,
            gpu_index=args.gpu_index, nvml_dir=str(args.nvml_dir) if args.nvml_dir else None,
            prefix_lengths=args.prefix_lengths, duration_hours=args.duration_hours,
            client_sha256=sha256(Path(__file__).with_name('bench_vllm_prefix.py').read_bytes()).hexdigest(),
            runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            scope='Serial stock vLLM cold/warm pairs with new token IDs in each pair.'))
        warmup = [measure_pair(url, MODEL, length, -index, 60)
                  for index, length in enumerate(args.prefix_lengths, 1)]
        save_json(args.output / 'warmup.json', warmup)
        if not all(pair['passed'] for pair in warmup):
            raise ValueError('The warm-up did not demonstrate cache reuse for every prefix length.')
        measured_at = time.monotonic()
        deadline = measured_at + args.duration_hours * 3600
        next_progress = measured_at + 30
        progress('running')
        with (args.output / 'pairs.jsonl').open('w', buffering=1) as records:
            for seed, length in enumerate(cycle(args.prefix_lengths)):
                run_time = time.monotonic()
                # Collect one sample per length even when the requested duration is short.
                if run_time >= deadline and seed >= len(args.prefix_lengths):
                    break
                pair = measure_pair(url, MODEL, length, seed, 60)
                pair['start_seconds'] = run_time - measured_at
                records.write(json.dumps(pair) + '\n')
                counts[length] += 1
                rows[length].append(pair)
                if time.monotonic() >= next_progress:
                    progress('running')
                    next_progress = time.monotonic() + 30
        status, exit_code = 'complete', 0
    except KeyboardInterrupt:
        status, exit_code = 'interrupted', 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        error = str(exc)
    finally:
        if server is not None:
            stop_server(server)
        summary = summarize({length: pairs for length, pairs in rows.items() if pairs})
        if summary:
            save_csv(args.output / 'summary.csv', summary)
        progress(status)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
