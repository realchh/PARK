#!/usr/bin/env python3
"""Shape-matched synthetic KV transfers; no model, attention, or TTFT claims.

Qwen2.5-Coder-7B FP16 layout: 28 layers, two tensors per layer,
shape [1, 4, prefix_tokens, 128]. One GPU buffer is reused for each direction.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone

from characterize import choose_gpu, inventory, package_versions, quantile, read_bytes
from characterize_demotion import save_csv, save_json, topology


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix-lengths', type=int, nargs='+',
                   default=[32768, 65536, 131072, 262144, 524288, 1048576])
    p.add_argument('--operations', nargs='+', choices=['allocate_copy', 'd2h', 'h2d', 'disk'],
                   default=['allocate_copy', 'd2h', 'h2d', 'disk'])
    p.add_argument('--gpu', default='auto')
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--disk-dir', type=Path)
    p.add_argument('--disk-cache', choices=['fadvise', 'buffered'], default='fadvise')
    p.add_argument('--output', type=Path, default=Path('results/transfers-long-01'))
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    if min(a.prefix_lengths + [a.repeats]) < 1 or a.warmup < 0:
        p.error('Lengths/repeats must be positive; warmup nonnegative.')
    if len(set(a.prefix_lengths)) != len(a.prefix_lengths) or len(set(a.operations)) != len(a.operations):
        p.error('Duplicate sizes/operations are not allowed.')
    if 'disk' in a.operations and a.disk_dir is None:
        p.error('--disk-dir is required for disk transfers.')
    return a


def kv_bytes(length):
    return 28 * 2 * 4 * length * 128 * 2


def memory_available():
    available = None
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            available = int(line.split()[1]) * 1024
            break
    if available is None:
        raise RuntimeError('Cannot determine available host memory.')
    # Respect the common cgroup-v2 container limit when it is tighter than host memory.
    try:
        limit = Path('/sys/fs/cgroup/memory.max').read_text().strip()
        if limit != 'max':
            used = int(Path('/sys/fs/cgroup/memory.current').read_text())
            available = min(available, max(0, int(limit) - used))
    except (OSError, ValueError):
        pass
    return available


def capacity_reason(size, gpu_free, host_free, disk_free=None):
    if size + 3 * 2**30 > gpu_free:
        return 'GPU free memory below one KV buffer plus 3 GiB reserve'
    if 4 * size + 4 * 2**30 > host_free:
        return 'Host available memory below conservative four-KV-buffer plus 4 GiB reserve'
    if disk_free is not None and size * 1.2 + 2**30 > disk_free:
        return 'Disk free space below one serialized cache plus reserve'
    return None


def summarize(rows):
    result = []
    for length, op, phase in sorted({(r['prefix_tokens'], r['operation'], r['phase']) for r in rows}):
        if phase == 'warmup':
            continue
        group = [r for r in rows if (r['prefix_tokens'], r['operation'], r['phase']) == (length, op, phase)]
        item = dict(prefix_tokens=length, operation=op, phase=phase, samples=len(group),
                    valid_samples=sum(r['valid'] for r in group))
        for metric in ['allocation_ms', 'transfer_ms', 'write_fsync_ms', 'read_deserialize_ms', 'total_ms']:
            values = [r[metric] for r in group if r['valid'] and r[metric] is not None]
            item[metric + '_median'] = quantile(values, .5) if values else None
            item[metric + '_p95'] = quantile(values, .95) if values else None
        result.append(item)
    return result


def run(a):
    if a.output.exists():
        raise RuntimeError(f'Output exists: {a.output}')
    gpu = choose_gpu(inventory(), a.gpu)
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in (None, '', gpu['uuid']):
        raise RuntimeError('CUDA_VISIBLE_DEVICES conflicts with GPU selection.')
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable.')
    if a.disk_cache == 'fadvise' and 'disk' in a.operations and not hasattr(os, 'posix_fadvise'):
        raise RuntimeError('fadvise requires Linux/POSIX support.')
    if a.disk_dir:
        a.disk_dir.mkdir(parents=True, exist_ok=True)
    a.output.mkdir(parents=True)
    meta = dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(),
                arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                python=sys.version, platform=sys.platform, torch_cuda=torch.version.cuda,
                gpu=gpu, packages=package_versions(), topology=topology(gpu),
                harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                layout=dict(layers=28, kv_heads=4, head_dim=128, dtype='float16'),
                scope='synthetic contiguous per-layer transfers, no model or inference',
                first_scope='first operation of each condition/size in one process; not a cold allocator',
                validation_scope='full constant-pattern comparison after timing; validation warms buffers',
                memory_scope='no weights resident; feasibility does not establish inference fit',
                skipped=[])
    save_json(a.output / 'metadata.json', meta)
    rows = []
    sync = torch.cuda.synchronize

    def allocate(length, device, pinned=False):
        return [torch.empty((1, 4, length, 128), dtype=torch.float16, device=device,
                            **({'pin_memory': pinned} if device == 'cpu' else {})) for _ in range(56)]

    def fill(tensors, zero=False):
        for i, t in enumerate(tensors):
            t.fill_(0 if zero else i + 1)

    def valid(tensors):
        return all(bool(torch.all(t == i + 1).item()) for i, t in enumerate(tensors))

    def copy(source, target):
        for src, dst in zip(source, target):
            dst.copy_(src, non_blocking=True)
        sync()

    try:
        with tempfile.TemporaryDirectory(prefix='park-transfer-', dir=a.disk_dir) as tmp, \
                (a.output / 'samples.jsonl').open('w') as log:
            path = Path(tmp) / 'cache.pt'
            for length in a.prefix_lengths:
                gc.collect()
                torch.cuda.empty_cache()
                size = kv_bytes(length)
                gpu_free = torch.cuda.mem_get_info()[0]
                host_free = memory_available()
                reason = capacity_reason(size, gpu_free, host_free,
                                         shutil.disk_usage(tmp).free if 'disk' in a.operations else None)
                if reason:
                    meta['skipped'].append(dict(prefix_tokens=length, kv_bytes=size, reason=reason,
                                                gpu_free_bytes=gpu_free, host_available_bytes=host_free))
                    save_json(a.output / 'metadata.json', meta)
                    print(f'prefix={length}: skipped ({reason})', flush=True)
                    continue
                gpu_cache = allocate(length, 'cuda:0')
                cpu_cache = allocate(length, 'cpu', True)
                fill(gpu_cache)
                fill(cpu_cache)
                sync()
                for op in a.operations:
                    for trial in range(-a.warmup - 1, a.repeats):
                        phase = 'first' if trial == -a.warmup - 1 else ('warmup' if trial < 0 else 'steady')
                        # Reset destination outside timing so a missing/partial copy cannot pass validation.
                        if op in ('h2d', 'disk'):
                            fill(gpu_cache, True)
                        elif op == 'd2h':
                            fill(cpu_cache, True)
                        sync()
                        loaded = destination = None
                        allocation_ms = transfer_ms = write_ms = read_ms = None
                        io_before = read_bytes()
                        start = time.perf_counter_ns()
                        if op == 'allocate_copy':
                            destination = allocate(length, 'cpu', True)
                            middle = time.perf_counter_ns()
                            allocation_ms = (middle - start) / 1e6
                            copy(gpu_cache, destination)
                            transfer_ms = (time.perf_counter_ns() - middle) / 1e6
                        elif op in ('d2h', 'h2d'):
                            copy(gpu_cache if op == 'd2h' else cpu_cache,
                                 cpu_cache if op == 'd2h' else gpu_cache)
                            transfer_ms = (time.perf_counter_ns() - start) / 1e6
                        else:
                            with path.open('wb') as f:
                                torch.save(cpu_cache, f)
                                f.flush()
                                os.fsync(f.fileno())
                            written = time.perf_counter_ns()
                            write_ms = (written - start) / 1e6
                            # Eviction request is outside read timing; write and read separately recorded.
                            if a.disk_cache == 'fadvise':
                                with path.open('rb') as f:
                                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                            io_before = read_bytes()
                            read_start = time.perf_counter_ns()
                            loaded = torch.load(path, map_location='cpu', weights_only=True)
                            middle = time.perf_counter_ns()
                            read_ms = (middle - read_start) / 1e6
                            copy(loaded, gpu_cache)
                            transfer_ms = (time.perf_counter_ns() - middle) / 1e6
                        end = time.perf_counter_ns()
                        io_after = read_bytes()
                        target = destination if op == 'allocate_copy' else (cpu_cache if op == 'd2h' else gpu_cache)
                        ok = valid(target)
                        row = dict(prefix_tokens=length, kv_bytes=size, operation=op, phase=phase, trial=trial,
                                   allocation_ms=allocation_ms, transfer_ms=transfer_ms,
                                   write_fsync_ms=write_ms, read_deserialize_ms=read_ms,
                                   total_ms=(end - start) / 1e6, valid=ok,
                                   process_read_bytes=io_after - io_before if io_after is not None and io_before is not None else None)
                        rows.append(row)
                        log.write(json.dumps(row) + '\n')
                        log.flush()
                        del target, loaded, destination
                        if not ok:
                            raise RuntimeError('Transfer pattern validation failed.')
                    print(f'prefix={length} operation={op}: valid', flush=True)
                del cpu_cache, gpu_cache
                if path.exists():
                    path.unlink()
        if rows:
            save_csv(a.output / 'summary.csv', summarize(rows))
        meta['status'] = 'complete_with_skips' if meta['skipped'] else 'complete'
        return 0 if rows else 2
    except BaseException as exc:
        meta.update(status='failed', error=str(exc))
        raise
    finally:
        meta['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save_json(a.output / 'metadata.json', meta)


def main(argv=None):
    a = arguments(argv)
    if a.dry_run:
        print(json.dumps(dict(scope='synthetic transfers only; not inference',
                             sizes=[dict(prefix_tokens=n, kv_gib=kv_bytes(n) / 2**30) for n in a.prefix_lengths],
                             operations=a.operations, repeats=a.repeats), indent=2))
        return 0
    try:
        return run(a)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f'Transfer benchmark stopped: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
