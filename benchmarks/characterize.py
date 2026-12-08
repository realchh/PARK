#!/usr/bin/env python3
"""Single-session KV characterization; no serving engine or simulated measurements.

Run --dry-run without ML dependencies. See notebooks/PARK_characterization_plan.ipynb.
The supported model family is Qwen2 (including Qwen2.5-Coder), Transformers 4.51.3.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='Qwen/Qwen2.5-Coder-7B')
    p.add_argument('--revision', default='main', help='Use an immutable model commit for published runs.')
    p.add_argument('--context', choices=['native', 'yarn-128k'], default='native',
                   help='Separate calibration series: native config or Qwen factor-4 YaRN up to 131072 total tokens.')
    p.add_argument('--gpu', default='auto', help='NVIDIA GPU UUID, or auto (exactly one RTX A6000).')
    p.add_argument('--prefix-lengths', type=int, nargs='+', default=[1024, 4096, 8192, 16384])
    p.add_argument('--suffix-length', type=int, default=256)
    p.add_argument('--modes', nargs='+', choices=['recompute', 'gpu', 'cpu', 'disk'],
                   default=['recompute', 'gpu', 'cpu'])
    p.add_argument('--batches', type=int, default=3)
    p.add_argument('--repeats', type=int, default=50)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--dtype', choices=['float16', 'bfloat16'], default='float16')
    p.add_argument('--disk-dir', type=Path, help='Required for disk mode; select a local SSD filesystem.')
    p.add_argument('--disk-cache', choices=['buffered', 'fadvise'], default='buffered',
                   help='fadvise requests per-file eviction; does not guarantee physical reads.')
    p.add_argument('--output', type=Path, default=Path('results/characterization'))
    p.add_argument('--local-files-only', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='Print matrix without imports, downloads, or writes.')
    p.add_argument('--check-env', action='store_true', help='Inspect GPU inventory and dependencies without loading a model.')
    a = p.parse_args(argv)
    if min(a.prefix_lengths + [a.suffix_length, a.batches, a.repeats, a.warmup]) < 1:
        p.error('Lengths, batches, repeats, and warmup must be positive.')
    if len(set(a.modes)) != len(a.modes) or len(set(a.prefix_lengths)) != len(a.prefix_lengths):
        p.error('Modes and prefix lengths must be unique.')
    if 'disk' in a.modes and a.disk_dir is None:
        p.error('--disk-dir is required for disk mode.')
    if a.gpu != 'auto' and not a.gpu.startswith('GPU-'):
        p.error('--gpu must be a GPU UUID (GPU-...), not an unstable device index.')
    return a


def inventory():
    command = ['nvidia-smi', '--query-gpu=uuid,name,pci.bus_id,memory.total,driver_version',
               '--format=csv,noheader,nounits']
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return [dict(zip(['uuid', 'name', 'pci_bus_id', 'memory_mib', 'driver'],
                     [x.strip() for x in row])) for row in csv.reader(result.stdout.splitlines())]


def choose_gpu(devices, requested):
    matches = [d for d in devices if (d['name'] == 'NVIDIA RTX A6000' if requested == 'auto'
                                     else d['uuid'] == requested)]
    if len(matches) != 1:
        raise RuntimeError('Cannot select one RTX A6000. Inspect nvidia-smi and pass --gpu GPU-<UUID>.')
    return matches[0]


def package_versions():
    result = {}
    for name in ['torch', 'transformers', 'safetensors', 'numpy']:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def matrix(a):
    return {'model': a.model, 'revision': a.revision, 'gpu': a.gpu,
            'context': a.context,
            'prefix_lengths': a.prefix_lengths, 'suffix_length': a.suffix_length,
            'modes': a.modes, 'batches': a.batches, 'repeats': a.repeats,
            'measured_requests': len(a.prefix_lengths) * len(a.modes) * a.batches * a.repeats,
            'backend': 'transformers-controlled-kv', 'disk_cache': a.disk_cache}


def configure_context(config, context):
    """Apply only the documented Qwen2.5-Coder-7B YaRN recipe, before model load."""
    if context == 'native':
        return config
    if (config.model_type != 'qwen2' or config.max_position_embeddings != 32768
            or config.rope_scaling is not None
            or getattr(config, 'use_sliding_window', False)
            or (config.hidden_size, config.num_hidden_layers, config.num_key_value_heads,
                config.num_attention_heads) != (3584, 28, 4, 28)):
        raise ValueError('yarn-128k requires the unscaled Qwen2.5-Coder-7B configuration.')
    config.rope_scaling = {'rope_type': 'yarn', 'factor': 4.0,
                           'original_max_position_embeddings': 32768}
    config.max_position_embeddings = 131072
    # Transformers 4.51.3 consults the numeric field even when window attention
    # is disabled. At exactly 131072 total tokens it otherwise creates a 32 GiB
    # dense FP16 mask. Full attention should use SDPA's causal fast path.
    config.sliding_window = None
    return config


def quantile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    lo = int(position)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['prefix_tokens'], row['mode']), []).append(row)
    result = []
    for (prefix, mode), group in sorted(groups.items()):
        valid = [r for r in group if r['logits_close']]
        item = {'prefix_tokens': prefix, 'mode': mode, 'samples': len(group),
                'valid_samples': len(valid), 'argmax_mismatches': sum(not r['token_match'] for r in group)}
        for metric in ['ttft_ms', 'restore_ms', 'forward_ms']:
            values = [r[metric] for r in valid]
            item[metric + '_mean'] = statistics.mean(values) if values else None
            item[metric + '_median'] = statistics.median(values) if values else None
            item[metric + '_p95'] = quantile(values, .95) if values else None
        result.append(item)
    return result


def read_bytes():
    try:
        for line in Path('/proc/self/io').read_text().splitlines():
            if line.startswith('read_bytes:'):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def run(a):
    devices = inventory()
    gpu = choose_gpu(devices, a.gpu)
    # This must happen before importing torch/CUDA; cuda:0 is now the selected UUID.
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible and visible != gpu['uuid']:
        raise RuntimeError('Existing CUDA_VISIBLE_DEVICES differs from selected UUID. '
                           'Use the assigned GPU UUID explicitly; do not override a scheduler allocation.')
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

    if transformers.__version__ != '4.51.3':
        raise RuntimeError('This harness requires transformers==4.51.3; use benchmarks/requirements.txt.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; check driver/device exposure before installing or running benchmarks.')
    if a.output.exists():
        raise RuntimeError(f'Output already exists: {a.output}. Choose a new directory to preserve earlier runs.')
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    dtype = getattr(torch, a.dtype)
    load = dict(revision=a.revision, local_files_only=a.local_files_only, trust_remote_code=False)
    config = AutoConfig.from_pretrained(a.model, **load)
    configure_context(config, a.context)
    if config.model_type != 'qwen2':
        raise RuntimeError('Only Qwen2-family full-attention models are supported by this harness.')
    if getattr(config, 'use_sliding_window', False):
        raise RuntimeError('Sliding-window cache accounting is outside this benchmark.')
    if max(a.prefix_lengths) + a.suffix_length > config.max_position_embeddings:
        raise RuntimeError('Requested prefix + suffix exceeds model context length.')
    tokenizer = AutoTokenizer.from_pretrained(a.model, **load)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, config=config, torch_dtype=dtype, attn_implementation='sdpa', **load).to('cuda:0').eval()
    a.output.mkdir(parents=True)
    metadata = {'started_utc': datetime.now(timezone.utc).isoformat(),
                'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                'gpu_inventory': devices, 'selected_gpu': gpu, 'python': sys.version,
                'platform': platform.platform(), 'packages': package_versions(),
                'torch_cuda': torch.version.cuda, 'model_commit': getattr(config, '_commit_hash', None),
                'model_config': config.to_dict(), 'status': 'running',
                'timing_scope': 'in-process synchronized wall time; inputs already on GPU; no HTTP/queueing',
                'disk_warning': 'fadvise is advisory; read_bytes is process-wide evidence, not a guarantee'}
    (a.output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True)
    (a.output / 'environment.txt').write_text(freeze.stdout)
    rows, preparation = [], []

    def sync():
        torch.cuda.synchronize()

    def timed(fn):
        sync()
        start = time.perf_counter_ns()
        value = fn()
        sync()
        return value, (time.perf_counter_ns() - start) / 1e6

    def move(cache, device, pin=False):
        def copy(t):
            target = torch.empty(t.shape, dtype=t.dtype, device=device,
                                 **({'pin_memory': pin} if device == 'cpu' else {}))
            target.copy_(t, non_blocking=True)
            return target
        return tuple(tuple(copy(t) for t in layer) for layer in cache)

    def nbytes(cache):
        return sum(t.numel() * t.element_size() for layer in cache for t in layer)

    @torch.inference_mode()
    def forward(ids, cache=None):
        past = DynamicCache.from_legacy_cache(cache) if cache is not None else None
        out = model(input_ids=ids, past_key_values=past, use_cache=True, logits_to_keep=1)
        token = out.logits[0, -1].argmax().item()
        logits = out.logits[0, -1].detach()
        # Only the final vocabulary vector remains; request KV dies on return.
        return token, logits

    @torch.inference_mode()
    def seed_prefix(ids):
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        return out.past_key_values.to_legacy_cache()

    # Temporary files are unique and cleaned on exit; never overwrite user cache files.
    if a.disk_dir:
        a.disk_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='park-kv-', dir=a.disk_dir) as scratch:
        cache_path = Path(scratch) / 'prefix.pt'
        with (a.output / 'samples.jsonl').open('w') as samples:
            for length in a.prefix_lengths:
                for batch in range(a.batches):
                    # A different deterministic code sequence per batch; same tokens for every mode.
                    fixture = '\n'.join(f'def task_{a.seed}_{batch}_{j}(x):\n    return x + {j}\n'
                                        for j in range(256))
                    base = tokenizer.encode(fixture, add_special_tokens=False)
                    ids = (base * ((length + a.suffix_length) // len(base) + 1))[:length + a.suffix_length]
                    token_hash = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                    full = torch.tensor([ids], device='cuda:0')
                    prefix, suffix = full[:, :length], full[:, length:]
                    reference, _ = timed(lambda: forward(full))
                    reference_token, reference_logits = reference[0], reference[1].float().cpu()
                    del reference
                    order = list(a.modes)
                    random.Random(a.seed + length + batch).shuffle(order)
                    for mode in order:
                        gpu_cache = cpu_cache = None
                        prep = {'prefix_tokens': length, 'batch': batch, 'mode': mode,
                                'prefix_prefill_ms': None, 'gpu_to_cpu_ms': None, 'disk_write_fsync_ms': None}
                        kv_bytes = 2 * config.num_hidden_layers * config.num_key_value_heads * (
                            config.hidden_size // config.num_attention_heads) * length * torch.empty((), dtype=dtype).element_size()
                        if mode != 'recompute':
                            gpu_cache, prep['prefix_prefill_ms'] = timed(lambda: seed_prefix(prefix))
                            assert nbytes(gpu_cache) == kv_bytes
                            assert all(t.shape[-2] == length for layer in gpu_cache for t in layer)
                        if mode in ('cpu', 'disk'):
                            cpu_cache, prep['gpu_to_cpu_ms'] = timed(lambda: move(gpu_cache, 'cpu', pin=True))
                            assert all(torch.equal(g.cpu(), c) for gl, cl in zip(gpu_cache, cpu_cache)
                                       for g, c in zip(gl, cl))
                            gpu_cache = None
                        if mode == 'disk':
                            start = time.perf_counter_ns()
                            with cache_path.open('wb') as handle:
                                torch.save(cpu_cache, handle)
                                handle.flush()
                                os.fsync(handle.fileno())
                            prep['disk_write_fsync_ms'] = (time.perf_counter_ns() - start) / 1e6
                            prep['disk_file_bytes'] = cache_path.stat().st_size
                            cpu_cache = None
                        gc.collect()
                        sync()
                        # Preserve allocator state across trials; do not empty_cache in timed regions.
                        for trial in range(-a.warmup, a.repeats):
                            if mode == 'disk' and a.disk_cache == 'fadvise':
                                if not hasattr(os, 'posix_fadvise'):
                                    raise RuntimeError('fadvise requires Linux/POSIX support.')
                                with cache_path.open('rb') as handle:
                                    os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                            torch.cuda.reset_peak_memory_stats()
                            io_before = read_bytes()
                            sync()
                            start = time.perf_counter_ns()
                            restored = loaded = None
                            restore_ms = 0.0
                            disk_read_ms = None
                            h2d_start = start
                            if mode == 'cpu':
                                restored = move(cpu_cache, 'cuda:0')
                            elif mode == 'disk':
                                loaded = torch.load(cache_path, map_location='cpu', weights_only=True)
                                disk_read_ms = (time.perf_counter_ns() - start) / 1e6
                                h2d_start = time.perf_counter_ns()
                                restored = move(loaded, 'cuda:0')
                            if mode in ('cpu', 'disk'):
                                sync()
                                restore_ms = (time.perf_counter_ns() - start) / 1e6
                            h2d_ms = (time.perf_counter_ns() - h2d_start) / 1e6 if mode in ('cpu', 'disk') else None
                            fwd_start = time.perf_counter_ns()
                            token, logits = forward(full if mode == 'recompute' else suffix,
                                                    gpu_cache if mode == 'gpu' else restored)
                            sync()
                            end = time.perf_counter_ns()
                            io_after = read_bytes()
                            observed = logits.float().cpu()
                            close = torch.allclose(observed, reference_logits, rtol=.01, atol=.1)
                            row = {'prefix_tokens': length, 'suffix_tokens': a.suffix_length,
                                   'mode': mode, 'batch': batch, 'trial': trial, 'token_sha256': token_hash,
                                   'kv_bytes': kv_bytes, 'kv_mib_per_token': kv_bytes / length / 2**20,
                                   'ttft_ms': (end - start) / 1e6, 'restore_ms': restore_ms,
                                   'disk_read_deserialize_ms': disk_read_ms, 'h2d_ms': h2d_ms,
                                   'forward_ms': (end - fwd_start) / 1e6,
                                   'restore_gib_per_s': kv_bytes / 2**30 / (restore_ms / 1000) if restore_ms else None,
                                   'token_match': token == reference_token, 'logits_close': close,
                                   'max_abs_logit_error': (observed - reference_logits).abs().max().item(),
                                   'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
                                   'disk_cache': a.disk_cache if mode == 'disk' else None,
                                   'process_read_bytes': io_after - io_before if io_after is not None and io_before is not None else None}
                            if trial >= 0:
                                rows.append(row)
                                samples.write(json.dumps(row) + '\n')
                                samples.flush()
                            del logits, observed, restored, loaded
                        preparation.append(prep)
                        (a.output / 'preparation.json').write_text(json.dumps(preparation, indent=2))
                        print(f'prefix={length} batch={batch} mode={mode}: {a.repeats} samples', flush=True)
                        gpu_cache = cpu_cache = None
                        gc.collect()
                    del full, prefix, suffix
    summary = summarize(rows)
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    with (a.output / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    metadata['status'] = 'complete' if all(r['logits_close'] for r in rows) else 'validation_failed'
    metadata['finished_utc'] = datetime.now(timezone.utc).isoformat()
    (a.output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    return 0 if metadata['status'] == 'complete' else 2


def main(argv=None):
    a = arguments(argv)
    if a.dry_run:
        print(json.dumps(matrix(a), indent=2))
        return 0
    if a.check_env:
        report = {'packages': package_versions(), 'python': platform.python_version()}
        try:
            report['gpus'] = inventory()
            report['selected_gpu'] = choose_gpu(report['gpus'], a.gpu)
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            report['gpu_error'] = str(exc)
        print(json.dumps(report, indent=2))
        return 1 if 'gpu_error' in report or any(v is None for v in report['packages'].values()) else 0
    output_existed = a.output.exists()
    try:
        return run(a)
    except (RuntimeError, ValueError, OSError, ImportError, subprocess.CalledProcessError) as exc:
        path = a.output / 'metadata.json'
        if not output_existed and path.exists():
            metadata = json.loads(path.read_text())
            if metadata.get('status') == 'running':
                metadata.update(status='failed', error=str(exc),
                                finished_utc=datetime.now(timezone.utc).isoformat())
                path.write_text(json.dumps(metadata, indent=2))
        print(f'Benchmark stopped: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
