#!/usr/bin/env python3
"""Isolated asynchronous prefetch lead-time sweep using measured restore p95.

A background thread loads/copies KV on a CUDA transfer stream while the main
thread schedules request arrival. Actual arrival lateness is measured, never
silently counted as successful overlap. No competing inference is simulated.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time

from characterize import choose_gpu, configure_context, inventory, package_versions, quantile, read_bytes
from characterize_demotion import MODEL_COMMIT, save_csv, save_json, topology


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='Qwen/Qwen2.5-Coder-7B')
    p.add_argument('--revision', default=MODEL_COMMIT)
    p.add_argument('--context', choices=['native', 'yarn-128k'], default='native')
    p.add_argument('--gpu', default='auto')
    p.add_argument('--prefix-lengths', type=int, nargs='+', default=[1024, 4096, 8192, 16384])
    p.add_argument('--suffix-length', type=int, default=256)
    p.add_argument('--tiers', nargs='+', choices=['cpu', 'disk'], default=['cpu'])
    p.add_argument('--lead-multipliers', type=float, nargs='+', default=[0, .5, 1, 2])
    p.add_argument('--calibration-root', type=Path, default=Path('results'))
    p.add_argument('--cpu-calibration', type=Path, help='Explicit characterization output for this context/size series.')
    p.add_argument('--disk-calibration', type=Path, help='Explicit disk characterization output for this context/size series.')
    p.add_argument('--reference-stat', choices=['median', 'p95'], default='p95')
    p.add_argument('--batches', type=int, default=3)
    p.add_argument('--repeats', type=int, default=50)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--dtype', choices=['float16', 'bfloat16'], default='float16')
    p.add_argument('--arrival-tolerance-ms', type=float, default=2.0)
    p.add_argument('--disk-dir', type=Path)
    p.add_argument('--disk-cache', choices=['buffered', 'fadvise'], default='fadvise')
    p.add_argument('--output', type=Path, default=Path('results/prefetch-cpu-01'))
    p.add_argument('--local-files-only', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    if min(a.prefix_lengths + [a.suffix_length, a.batches, a.repeats]) < 1 or a.warmup < 0:
        p.error('Positive lengths/batches/repeats and nonnegative warmup required.')
    for values in [a.prefix_lengths, a.tiers, a.lead_multipliers]:
        if len(set(values)) != len(values):
            p.error('Duplicate matrix entries are not allowed.')
    if any(not math.isfinite(x) or x < 0 for x in a.lead_multipliers):
        p.error('Lead multipliers must be finite and nonnegative.')
    if not math.isfinite(a.arrival_tolerance_ms) or a.arrival_tolerance_ms < 0:
        p.error('Arrival tolerance must be finite and nonnegative.')
    if 'disk' in a.tiers and a.disk_dir is None:
        p.error('Disk prefetch requires --disk-dir.')
    if a.gpu != 'auto' and not a.gpu.startswith('GPU-'):
        p.error('Use a GPU UUID or auto.')
    return a


def calibration(a, gpu_uuid=None):
    entries, sources = {}, {}
    for tier in a.tiers:
        directory = a.calibration_root / ('cpu-gpu-01' if tier == 'cpu' else f'disk-{a.disk_cache}-01')
        directory = getattr(a, tier + '_calibration') or directory
        meta = json.loads((directory / 'metadata.json').read_text())
        if meta['status'] != 'complete':
            raise ValueError(f'Incomplete calibration: {directory}')
        if meta['arguments'].get('context', 'native') != a.context:
            raise ValueError(f'Calibration context mismatch: {directory}')
        if tier == 'disk' and meta['arguments']['disk_cache'] != a.disk_cache:
            raise ValueError(f'Calibration disk-cache policy mismatch: {directory}')
        for field in ['model', 'dtype', 'suffix_length']:
            if meta['arguments'][field] != getattr(a, field):
                raise ValueError(f'Calibration {field} mismatch: {directory}')
        if meta['model_commit'] != a.revision:
            raise ValueError('Use the immutable model revision matching calibration.')
        if gpu_uuid is not None and meta['selected_gpu']['uuid'] != gpu_uuid:
            raise ValueError('Calibration GPU UUID differs from selected GPU.')
        data = (directory / 'summary.json').read_bytes()
        sources[tier] = {'directory': str(directory), 'summary_sha256': hashlib.sha256(data).hexdigest(),
                         'metadata_sha256': hashlib.sha256((directory / 'metadata.json').read_bytes()).hexdigest()}
        rows = {r['prefix_tokens']: r for r in json.loads(data) if r['mode'] == tier}
        for length in a.prefix_lengths:
            row = rows.get(length)
            if row is None or row['valid_samples'] != row['samples'] or row['samples'] < 1:
                raise ValueError(f'Missing/invalid calibration: {tier}, {length}')
            value = row['restore_ms_' + a.reference_stat]
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Calibration restore time must be positive and finite.')
            entries[tier, length] = value
    return entries, sources


def plan(a):
    values, sources = calibration(a)
    return {'model': a.model, 'revision': a.revision, 'context': a.context, 'calibration': sources,
            'lead_times_ms': [{'tier': tier, 'prefix_tokens': length,
                               'reference_restore_ms': values[tier, length],
                               'leads_ms': [factor * values[tier, length] for factor in a.lead_multipliers]}
                              for tier in a.tiers for length in a.prefix_lengths],
            'measured_samples': len(a.prefix_lengths) * a.batches * a.repeats *
                                (1 + len(a.tiers) * len(a.lead_multipliers)),
            'scope': 'GPU baseline plus prefetch; zero lead is demand restore with the same background machinery'}


def summarize(rows):
    groups = {}
    for r in rows:
        if r['phase'] == 'measured':
            groups.setdefault((r['prefix_tokens'], r['tier'], r['lead_multiplier']), []).append(r)
    result = []
    for (length, tier, factor), group in sorted(groups.items()):
        valid = [r for r in group if r['logits_close'] and r['arrival_timing_valid']]
        item = {'prefix_tokens': length, 'tier': tier, 'lead_multiplier': factor, 'samples': len(group),
                'numerically_valid': sum(r['logits_close'] for r in group),
                'late_arrivals': sum(not r['arrival_timing_valid'] for r in group), 'usable_samples': len(valid),
                'token_mismatches': sum(not r['token_match'] for r in group)}
        for metric in ['ttft_ms', 'residual_restore_ms', 'ready_hold_ms', 'ready_hold_mib_s',
                       'actual_lead_ms', 'signal_to_ready_ms', 'restore_ms', 'arrival_lateness_ms']:
            values = [r[metric] for r in valid if r[metric] is not None]
            item[metric + '_median'] = statistics.median(values) if values else None
            item[metric + '_p95'] = quantile(values, .95) if values else None
        item['ready_before_request_rate'] = statistics.mean(r['ready_before_request'] for r in valid) if valid else None
        result.append(item)
    return result


def run(a):
    if a.output.exists():
        raise RuntimeError('Output exists; choose a new directory.')
    gpu = choose_gpu(inventory(), a.gpu)
    refs, provenance = calibration(a, gpu['uuid'])
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible and visible != gpu['uuid']:
        raise RuntimeError('Existing CUDA_VISIBLE_DEVICES differs from selected GPU UUID.')
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

    if transformers.__version__ != '4.51.3' or not torch.cuda.is_available():
        raise RuntimeError('Requires CUDA and the pinned Transformers 4.51.3 environment.')
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    load = dict(revision=a.revision, local_files_only=a.local_files_only, trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(a.model, **load)
    configure_context(cfg, a.context)
    if cfg.model_type != 'qwen2' or getattr(cfg, 'use_sliding_window', False):
        raise RuntimeError('Only full-attention Qwen2 models supported.')
    if max(a.prefix_lengths) + a.suffix_length > cfg.max_position_embeddings:
        raise RuntimeError('Requested prompt exceeds model context.')
    tokenizer = AutoTokenizer.from_pretrained(a.model, **load)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, config=cfg, torch_dtype=getattr(torch, a.dtype), attn_implementation='sdpa', **load).to('cuda:0').eval()
    a.output.mkdir(parents=True)
    metadata = {'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
                'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                'gpu': gpu, 'topology': topology(gpu), 'packages': package_versions(), 'calibration': provenance,
                'model_commit': getattr(cfg, '_commit_hash', None),
                'model_config': cfg.to_dict(), 'torch_cuda': torch.version.cuda,
                'harness_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'scope': 'isolated asynchronous demand/prefetch; no background inference, false hints, or cancellation',
                'hold_scope': 'ready-to-request GPU holding only; excludes allocation/partial residency during transfer'}
    save_json(a.output / 'metadata.json', metadata)
    frozen = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True)
    (a.output / 'environment.txt').write_text(frozen.stdout)
    stream = torch.cuda.Stream()

    @torch.inference_mode()
    def predict(ids, cache=None):
        out = model(input_ids=ids, past_key_values=DynamicCache.from_legacy_cache(cache) if cache else None,
                    use_cache=True, logits_to_keep=1)
        token = out.logits[0, -1].argmax().item()
        return token, out.logits[0, -1].detach()

    def move(cache, target, pinned=False):
        def copy(t):
            dst = torch.empty(t.shape, dtype=t.dtype, device=target,
                              **({'pin_memory': pinned} if target == 'cpu' else {}))
            dst.copy_(t, non_blocking=True)
            return dst
        return tuple(tuple(copy(t) for t in layer) for layer in cache)

    def write_file(path, cache):
        with path.open('wb') as handle:
            torch.save(cache, handle)
            handle.flush()
            os.fsync(handle.fileno())

    rows = []
    if a.disk_dir:
        a.disk_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='park-prefetch-', dir=a.disk_dir) as scratch, \
            ThreadPoolExecutor(max_workers=1) as pool, (a.output / 'samples.jsonl').open('w') as log:
        # Warm thread creation/device binding, not the timed cache transfer.
        pool.submit(lambda: torch.cuda.set_device(0)).result()
        for length in a.prefix_lengths:
            for batch in range(a.batches):
                fixture = '\n'.join(f'def task_{a.seed}_{batch}_{j}(x):\n    return x + {j}\n' for j in range(256))
                base = tokenizer.encode(fixture, add_special_tokens=False)
                ids = (base * ((length + a.suffix_length) // len(base) + 1))[:length + a.suffix_length]
                token_hash = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                full = torch.tensor([ids], device='cuda:0')
                suffix = full[:, length:]
                with torch.inference_mode():
                    token, logits = predict(full)
                    reference_token, reference_logits = token, logits.float().cpu()
                    del logits
                    seeded = model(input_ids=full[:, :length], use_cache=True, logits_to_keep=1)
                    gpu_cache = seeded.past_key_values.to_legacy_cache()
                    del seeded
                torch.cuda.synchronize()
                kv_bytes = sum(t.numel() * t.element_size() for layer in gpu_cache for t in layer)
                expected_bytes = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * (
                    cfg.hidden_size // cfg.num_attention_heads) * length * gpu_cache[0][0].element_size()
                if kv_bytes != expected_bytes or any(t.shape[-2] != length for layer in gpu_cache for t in layer):
                    raise RuntimeError('Actual KV size differs from the expected full-prefix cache.')

                def record(tier, factor, trial, start, end, token, logits, metrics):
                    observed = logits.float().cpu()
                    row = {'prefix_tokens': length, 'suffix_tokens': a.suffix_length, 'batch': batch,
                           'tier': tier, 'lead_multiplier': factor, 'trial': trial,
                           'phase': 'warmup' if trial < 0 else 'measured', 'kv_bytes': kv_bytes,
                           'token_sha256': token_hash, 'ttft_ms': (end-start)*1000,
                           'token_match': token == reference_token,
                           'logits_close': torch.allclose(observed, reference_logits, rtol=.01, atol=.1),
                           'max_abs_logit_error': (observed-reference_logits).abs().max().item(), **metrics}
                    rows.append(row)
                    log.write(json.dumps(row)+'\n')
                    log.flush()

                for trial in range(-a.warmup, a.repeats):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    token, logits = predict(suffix, gpu_cache)
                    torch.cuda.synchronize()
                    end = time.perf_counter()
                    record('gpu', 0., trial, start, end, token, logits,
                           dict(residual_restore_ms=0., ready_hold_ms=0., ready_hold_mib_s=0.,
                                actual_lead_ms=0., signal_to_ready_ms=None, restore_ms=0.,
                                arrival_lateness_ms=0., arrival_timing_valid=True, ready_before_request=True))
                    del logits
                cpu_seed = move(gpu_cache, 'cpu', pinned=True)
                torch.cuda.synchronize()
                if not all(torch.equal(g.cpu(), c) for gl, cl in zip(gpu_cache, cpu_seed) for g, c in zip(gl, cl)):
                    raise RuntimeError('CPU seed copy failed validation.')
                gpu_cache = None
                cache_file = Path(scratch) / 'kv.pt'
                if 'disk' in a.tiers:
                    write_file(cache_file, cpu_seed)
                cpu_source = cpu_seed if 'cpu' in a.tiers else None
                del cpu_seed
                gc.collect()
                cases = [(tier, factor) for tier in a.tiers for factor in a.lead_multipliers]
                random.Random(a.seed+length+batch).shuffle(cases)
                for tier, factor in cases:
                    if tier == 'disk':
                        # Disk trials have no live application CPU-cache copy.
                        cpu_source = None
                        gc.collect()
                    elif cpu_source is None:
                        loaded_seed = torch.load(cache_file, map_location='cpu', weights_only=True)
                        cpu_source = move(loaded_seed, 'cpu', pinned=True)
                        del loaded_seed
                    lead_ms = factor * refs[tier, length]
                    for trial in range(-a.warmup, a.repeats):
                        if tier == 'disk' and a.disk_cache == 'fadvise':
                            with cache_file.open('rb') as handle:
                                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                        torch.cuda.synchronize()

                        def restore():
                            started = time.perf_counter()
                            io_start = read_bytes()
                            with torch.inference_mode(), torch.cuda.stream(stream):
                                loaded = torch.load(cache_file, map_location='cpu', weights_only=True) if tier == 'disk' else cpu_source
                                read_done = time.perf_counter()
                                restored = move(loaded, 'cuda:0')
                                done = torch.cuda.Event()
                                done.record(stream)
                                done.synchronize()
                            ready = time.perf_counter()
                            io_end = read_bytes()
                            return restored, dict(started=started, ready=ready,
                                                  read_deserialize_ms=(read_done-started)*1000 if tier == 'disk' else None,
                                                  process_read_bytes=io_end-io_start if io_end is not None and io_start is not None else None)

                        signal = time.perf_counter()
                        future = pool.submit(restore)
                        scheduled = signal + lead_ms/1000
                        delay = scheduled-time.perf_counter()
                        if delay > 0:
                            time.sleep(delay)
                        arrival = time.perf_counter()
                        cache, info = future.result()
                        token, logits = predict(suffix, cache)
                        torch.cuda.synchronize()
                        end = time.perf_counter()
                        lateness = max(0., (arrival-scheduled)*1000)
                        hold = max(0., (arrival-info['ready'])*1000)
                        record(tier, factor, trial, arrival, end, token, logits,
                               dict(scheduled_lead_ms=lead_ms, actual_lead_ms=(arrival-signal)*1000,
                                    reference_restore_ms=refs[tier, length], arrival_lateness_ms=lateness,
                                    arrival_timing_valid=lateness <= a.arrival_tolerance_ms,
                                    residual_restore_ms=max(0., (info['ready']-arrival)*1000),
                                    ready_before_request=info['ready'] <= arrival,
                                    ready_hold_ms=hold, ready_hold_mib_s=kv_bytes/2**20*hold/1000,
                                    restore_ms=(info['ready']-info['started'])*1000,
                                    signal_to_ready_ms=(info['ready']-signal)*1000,
                                    worker_queue_ms=(info['started']-signal)*1000,
                                    disk_read_deserialize_ms=info['read_deserialize_ms'],
                                    process_read_bytes=info['process_read_bytes'],
                                    disk_cache=a.disk_cache if tier == 'disk' else None))
                        del cache, future, logits
                    print(f'prefix={length} batch={batch} tier={tier} lead={factor}x: {a.repeats} samples', flush=True)
                cpu_source = None
                del full, suffix, reference_logits
                gc.collect()
    save_csv(a.output / 'summary.csv', summarize(rows))
    measured = [r for r in rows if r['phase'] == 'measured']
    expected_count = len(a.prefix_lengths) * a.batches * a.repeats * (1 + len(a.tiers) * len(a.lead_multipliers))
    if len(measured) != expected_count:
        raise RuntimeError('Measured sample count differs from planned matrix.')
    metadata.update(status='complete' if all(r['logits_close'] for r in rows) else 'validation_failed',
                    measured_samples=len(measured),
                    late_measured_arrivals=sum(not r['arrival_timing_valid'] for r in rows if r['phase']=='measured'),
                    finished_utc=datetime.now(timezone.utc).isoformat())
    save_json(a.output / 'metadata.json', metadata)
    return 0 if metadata['status'] == 'complete' else 2


def main(argv=None):
    a = arguments(argv)
    try:
        if a.dry_run:
            print(json.dumps(plan(a), indent=2))
            return 0
        return run(a)
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        print(f'Prefetch benchmark stopped: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
