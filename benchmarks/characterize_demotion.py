#!/usr/bin/env python3
"""Measure pinned allocation and synchronized GPU->CPU KV demotion separately.

Each prefix/condition/replicate runs in its own fresh subprocess. No model inference
is timed. First observations are retained separately from warmup and steady trials.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

from characterize import choose_gpu, configure_context, inventory, package_versions, quantile


CONDITIONS = ['allocate', 'copy_reused', 'allocate_copy']
MODEL_COMMIT = '0396a76181e127dfc13e5c5ec48a8cee09938b02'


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='Qwen/Qwen2.5-Coder-7B')
    p.add_argument('--revision', default=MODEL_COMMIT)
    p.add_argument('--context', choices=['native', 'yarn-128k'], default='native')
    p.add_argument('--gpu', default='auto', help='auto selects exactly one RTX A6000; otherwise use GPU UUID.')
    p.add_argument('--prefix-lengths', type=int, nargs='+', default=[1024, 4096, 8192, 16384])
    p.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=CONDITIONS)
    p.add_argument('--processes', type=int, default=5, help='Fresh subprocess replicates per prefix/condition.')
    p.add_argument('--repeats', type=int, default=50, help='Steady measured trials per subprocess.')
    p.add_argument('--warmup', type=int, default=3, help='Trials between the first observation and steady trials.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--dtype', choices=['float16', 'bfloat16'], default='float16')
    p.add_argument('--output', type=Path, default=Path('results/demotion-01'))
    p.add_argument('--local-files-only', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--_replicate', type=int, default=0, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if min(a.prefix_lengths + [a.processes, a.repeats]) < 1 or a.warmup < 0:
        p.error('Lengths, processes, and repeats must be positive; warmup must be nonnegative.')
    if len(set(a.prefix_lengths)) != len(a.prefix_lengths) or len(set(a.conditions)) != len(a.conditions):
        p.error('Duplicate prefix lengths or conditions are not allowed.')
    if a.gpu != 'auto' and not a.gpu.startswith('GPU-'):
        p.error('Select a GPU UUID, not an unstable device index.')
    if a._worker and (len(a.prefix_lengths) != 1 or len(a.conditions) != 1):
        p.error('Internal workers require exactly one prefix and condition.')
    return a


def plan(a):
    workers = len(a.prefix_lengths) * len(a.conditions) * a.processes
    return {'backend': 'transformers-real-kv', 'model': a.model, 'revision': a.revision,
            'context': a.context,
            'prefix_lengths': a.prefix_lengths, 'conditions': a.conditions,
            'fresh_processes': workers, 'first_observations': workers,
            'steady_observations': workers * a.repeats,
            'warmup_observations': workers * a.warmup,
            'note': 'Fresh process per prefix/condition/replicate; model loads once per worker. '
                    'First means first benchmark operation after model prefill, not an untouched OS/CUDA runtime.'}


def trials(a):
    return ([('first', 0)] + [('warmup', i) for i in range(a.warmup)]
            + [('steady', i) for i in range(a.repeats)])


def summary(rows, by_process=False):
    groups = {}
    for r in rows:
        if r['phase'] == 'warmup':
            continue
        key = (r['prefix_tokens'], r['condition'], r['phase'])
        if by_process:
            key += (r['replicate'],)
        groups.setdefault(key, []).append(r)
    result = []
    for key, group in sorted(groups.items()):
        item = dict(zip(['prefix_tokens', 'condition', 'phase', 'replicate'], key))
        valid = [r for r in group if r['valid']]
        item.update(samples=len(group), valid_samples=len(valid),
                    processes=len({r['replicate'] for r in group}))
        for metric in ['allocation_ms', 'copy_ms', 'total_ms']:
            values = [r[metric] for r in valid if r[metric] is not None]
            for suffix, fn in [('mean', statistics.mean), ('median', statistics.median),
                               ('p95', lambda x: quantile(x, .95))]:
                item[metric + '_' + suffix] = fn(values) if values else None
        result.append(item)
    return result


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def save_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def topology(gpu):
    domain, bus, device = gpu['pci_bus_id'].lower().split(':')
    pci = f'{int(domain, 16):04x}:{bus}:{device}'
    try:
        node = (Path('/sys/bus/pci/devices') / pci / 'numa_node').read_text().strip()
    except OSError:
        node = None
    return {'cpu_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
            'gpu_numa_node': node, 'numa_policy': 'inherited; not changed by harness'}


def worker(a):
    # Set visibility before any CUDA/PyTorch imports, including model imports.
    gpu = choose_gpu(inventory(), a.gpu)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible and visible != gpu['uuid']:
        raise RuntimeError('CUDA_VISIBLE_DEVICES differs from selected UUID; preserve scheduler allocation.')
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if transformers.__version__ != '4.51.3':
        raise RuntimeError('Use transformers==4.51.3 from benchmarks/requirements.txt.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; execute in a GPU-enabled host shell.')
    a.output.mkdir(parents=True, exist_ok=False)
    length, condition = a.prefix_lengths[0], a.conditions[0]
    meta = {'status': 'running', 'pid': os.getpid(), 'replicate': a._replicate,
            'prefix_tokens': length, 'condition': condition, 'gpu': gpu,
            'topology': topology(gpu), 'packages': package_versions(),
            'started_utc': datetime.now(timezone.utc).isoformat()}
    save_json(a.output / 'metadata.json', meta)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    load = dict(revision=a.revision, local_files_only=a.local_files_only, trust_remote_code=False)
    config = AutoConfig.from_pretrained(a.model, **load)
    configure_context(config, a.context)
    if config.model_type != 'qwen2' or getattr(config, 'use_sliding_window', False):
        raise RuntimeError('Only full-attention Qwen2 models are supported.')
    if length > config.max_position_embeddings:
        raise RuntimeError('Prefix exceeds model context limit.')
    tokenizer = AutoTokenizer.from_pretrained(a.model, **load)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, config=config, torch_dtype=getattr(torch, a.dtype), attn_implementation='sdpa', **load).to('cuda:0').eval()
    # Match the original harness's batch-0 fixture to obtain actual model KV layouts.
    fixture = '\n'.join(f'def task_{a.seed}_0_{j}(x):\n    return x + {j}\n' for j in range(256))
    base = tokenizer.encode(fixture, add_special_tokens=False)
    ids = (base * (length // len(base) + 1))[:length]
    with torch.inference_mode():
        out = model(input_ids=torch.tensor([ids], device='cuda:0'), use_cache=True, logits_to_keep=1)
        source = out.past_key_values.to_legacy_cache()
    del out
    torch.cuda.synchronize()
    tensors = [t for layer in source for t in layer]
    kv_bytes = sum(t.numel() * t.element_size() for t in tensors)
    expected = 2 * config.num_hidden_layers * config.num_key_value_heads * (
        config.hidden_size // config.num_attention_heads) * length * tensors[0].element_size()
    if kv_bytes != expected or any(t.shape[-2] != length for t in tensors):
        raise RuntimeError('Actual KV size or prefix length differs from expected full-attention cache.')
    meta.update(model_commit=getattr(config, '_commit_hash', None), torch_cuda=torch.version.cuda,
                context=a.context, model_config=config.to_dict(),
                token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(), kv_bytes=kv_bytes,
                tensor_shapes=[list(t.shape) for t in tensors], tensor_strides=[list(t.stride()) for t in tensors],
                buffer_layout='contiguous pinned CPU tensors; same shape/dtype as original harness',
                first_scope='first benchmark operation after model load/prefill; no prior benchmark pinned allocation')

    def allocate():
        return [torch.empty(t.shape, dtype=t.dtype, device='cpu', pin_memory=True) for t in tensors]

    def copy_into(destination):
        for dst, src in zip(destination, tensors):
            dst.copy_(src, non_blocking=True)

    reused = None
    if condition == 'copy_reused':
        start = time.perf_counter_ns()
        reused = allocate()
        meta['reused_buffer_setup_allocation_ms'] = (time.perf_counter_ns() - start) / 1e6
        meta['first_scope'] = 'first benchmark copy after model prefill and allocating its reusable pinned buffers'
    save_json(a.output / 'metadata.json', meta)
    reference = None
    all_valid = True
    with (a.output / 'samples.jsonl').open('w') as handle:
        for phase, trial in trials(a):
            # Synchronize outside timing; copying includes completion synchronization.
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            destination = reused if condition == 'copy_reused' else allocate()
            after_allocate = time.perf_counter_ns()
            if condition != 'allocate':
                copy_into(destination)
                torch.cuda.synchronize()
            end = time.perf_counter_ns()
            allocation_ms = (after_allocate - start) / 1e6 if condition != 'copy_reused' else None
            copy_ms = (end - after_allocate) / 1e6 if condition != 'allocate' else None
            # No comparisons, reference copies, logging, or frees in the timed interval.
            valid = all(dst.is_pinned() and dst.shape == src.shape and dst.dtype == src.dtype
                        for dst, src in zip(destination, tensors))
            if condition != 'allocate':
                if reference is None:
                    # Deliberately after the first measured demotion: do not warm D2H beforehand.
                    reference = [src.cpu() for src in tensors]
                valid = valid and all(torch.equal(dst, ref) for dst, ref in zip(destination, reference))
            row = {'prefix_tokens': length, 'condition': condition, 'replicate': a._replicate,
                   'pid': os.getpid(), 'phase': phase, 'trial': trial, 'kv_bytes': kv_bytes,
                   'allocation_ms': allocation_ms, 'copy_ms': copy_ms,
                   'total_ms': (end - start) / 1e6,
                   'copy_gib_per_s': kv_bytes / 2**30 / (copy_ms / 1000) if copy_ms else None,
                   'valid': valid, 'validation': 'pinned-shape-dtype' if condition == 'allocate' else 'bitwise-KV',
                   'token_sha256': meta['token_sha256']}
            all_valid = all_valid and valid
            handle.write(json.dumps(row) + '\n')
            handle.flush()
            # Freed buffers may be retained by PyTorch's pinned allocator. No allocator flushing.
            del destination
    meta.update(status='complete' if all_valid else 'validation_failed',
                finished_utc=datetime.now(timezone.utc).isoformat())
    save_json(a.output / 'metadata.json', meta)
    return 0 if all_valid else 2


def collect(a):
    if a.output.exists():
        raise RuntimeError(f'Output already exists: {a.output}; choose a new directory.')
    gpu = choose_gpu(inventory(), a.gpu)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible and visible != gpu['uuid']:
        raise RuntimeError('Existing CUDA_VISIBLE_DEVICES differs from selected GPU UUID.')
    a.output.mkdir(parents=True)
    meta = {'status': 'running', 'plan': plan(a), 'gpu': gpu, 'python': sys.version,
            'platform': platform.platform(), 'topology': topology(gpu),
            'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
            'started_utc': datetime.now(timezone.utc).isoformat()}
    save_json(a.output / 'metadata.json', meta)
    frozen = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True)
    (a.output / 'environment.txt').write_text(frozen.stdout)
    jobs = [(length, condition, replicate) for length in a.prefix_lengths
            for condition in a.conditions for replicate in range(a.processes)]
    random.Random(a.seed).shuffle(jobs)
    save_json(a.output / 'schedule.json', jobs)
    rows = []
    try:
        for index, (length, condition, replicate) in enumerate(jobs):
            case = a.output / 'workers' / f'{length}-{condition}-{replicate}'
            command = [sys.executable, str(Path(__file__).resolve()), '--_worker',
                       '--_replicate', str(replicate), '--prefix-lengths', str(length),
                       '--conditions', condition, '--processes', '1', '--repeats', str(a.repeats),
                       '--warmup', str(a.warmup), '--seed', str(a.seed), '--dtype', a.dtype,
                       '--model', a.model, '--revision', a.revision, '--context', a.context,
                       '--gpu', gpu['uuid'], '--output', str(case)]
            if a.local_files_only:
                command.append('--local-files-only')
            print(f'Worker {index + 1}/{len(jobs)}: prefix={length}, {condition}, replicate={replicate}', flush=True)
            subprocess.run(command, check=True)
            rows.extend(json.loads(line) for line in (case / 'samples.jsonl').read_text().splitlines())
        with (a.output / 'samples.jsonl').open('w') as handle:
            for row in rows:
                handle.write(json.dumps(row) + '\n')
        save_csv(a.output / 'summary.csv', summary(rows))
        save_csv(a.output / 'per_process_summary.csv', summary(rows, by_process=True))
        if len(rows) != len(jobs) * (1 + a.warmup + a.repeats) or not all(r['valid'] for r in rows):
            raise RuntimeError('Sample count or validation failed; inspect raw worker outputs.')
        meta['status'] = 'complete'
    except BaseException as exc:
        meta.update(status='failed', error=str(exc))
        raise
    finally:
        meta['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save_json(a.output / 'metadata.json', meta)
    print(f'Completed: {a.output / "summary.csv"}', flush=True)
    return 0


def main(argv=None):
    a = arguments(argv)
    if a.dry_run:
        print(json.dumps(plan(a), indent=2))
        return 0
    try:
        return worker(a) if a._worker else collect(a)
    except (OSError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        print(f'Demotion benchmark stopped: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
