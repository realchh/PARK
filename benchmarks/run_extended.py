#!/usr/bin/env python3
"""Run separate native/YaRN and synthetic-transfer calibration series sequentially.

Smoke validates feasibility and numeric consistency; full collects repeated samples.
Each inference size gets its own subprocess and output, preserving smaller successes
if a larger job runs out of memory. No cost extrapolation or replay update is done.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone

from characterize_demotion import MODEL_COMMIT, save_json


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['smoke', 'full'], default='smoke')
    p.add_argument('--contexts', nargs='+', choices=['native', 'yarn-128k'], default=['native', 'yarn-128k'])
    p.add_argument('--sections', nargs='+', choices=['inference', 'demotion', 'prefetch', 'transfers'],
                   default=['inference', 'demotion', 'prefetch', 'transfers'])
    p.add_argument('--native-lengths', type=int, nargs='+', default=[24576, 32512])
    p.add_argument('--yarn-lengths', type=int, nargs='+', default=[16384, 32512, 49152, 65536, 98304, 130816])
    p.add_argument('--transfer-lengths', type=int, nargs='+', default=[32768, 65536, 131072, 262144, 524288, 1048576])
    p.add_argument('--repeats', type=int, default=10, help='Full-phase steady repeats (per batch for inference/prefetch).')
    p.add_argument('--gpu', default='auto')
    p.add_argument('--revision', default=MODEL_COMMIT)
    p.add_argument('--disk-dir', type=Path)
    p.add_argument('--disk-cache', choices=['fadvise', 'buffered'], default='fadvise')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--inference-root', type=Path,
                   help='Existing run_extended output containing successful inference calibrations when omitting inference.')
    p.add_argument('--local-files-only', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--resume', action='store_true', help='Preserve successful jobs and archive/retry incomplete jobs with the same matrix.')
    p.add_argument('--status', action='store_true', help='Show saved job states and whether the suite lock is held; requires only --output.')
    a = p.parse_args(argv)
    if a.status:
        return a
    if a.disk_dir is None:
        p.error('--disk-dir is required unless using --status.')
    if min(a.native_lengths + a.yarn_lengths + a.transfer_lengths + [a.repeats]) < 1:
        p.error('Lengths and repeats must be positive.')
    if max(a.native_lengths) + 256 > 32768 or max(a.yarn_lengths) + 256 > 131072:
        p.error('Prefix plus 256-token suffix exceeds selected context limit.')
    for values in [a.contexts, a.sections, a.native_lengths, a.yarn_lengths, a.transfer_lengths]:
        if len(set(values)) != len(values):
            p.error('Duplicate matrix entries are not allowed.')
    if 'prefetch' in a.sections and 'inference' not in a.sections and a.inference_root is None:
        p.error('Prefetch requires inference in this suite or --inference-root.')
    return a


def jobs(a):
    root = Path(__file__).resolve().parent
    smoke = a.phase == 'smoke'
    repeats, batches, warmup = (2, 1, 1) if smoke else (a.repeats, 3, 3)
    common = ['--gpu', a.gpu, '--revision', a.revision]
    if a.local_files_only:
        common += ['--local-files-only']
    result = []
    for context in a.contexts:
        lengths = a.native_lengths if context == 'native' else a.yarn_lengths
        for length in lengths:
            stem = f'{context}-{length}'
            calibration = (a.output if 'inference' in a.sections else a.inference_root) / f'{stem}-inference' if ('inference' in a.sections or a.inference_root) else None
            case = ['--context', context, '--prefix-lengths', str(length)]
            for section in ['inference', 'demotion', 'prefetch']:
                if section not in a.sections:
                    continue
                output = a.output / f'{stem}-{section}'
                command = [sys.executable, str(root / {'inference': 'characterize.py',
                           'demotion': 'characterize_demotion.py', 'prefetch': 'characterize_prefetch.py'}[section])]
                command += common + case + ['--repeats', str(repeats), '--warmup', str(warmup), '--output', str(output)]
                if section != 'demotion':
                    command += ['--batches', str(batches), '--disk-dir', str(a.disk_dir), '--disk-cache', a.disk_cache]
                if section == 'inference':
                    command += ['--modes', 'recompute', 'gpu', 'cpu', 'disk']
                elif section == 'demotion':
                    command += ['--processes', '1' if smoke else '5']
                else:
                    command += ['--tiers', 'cpu', 'disk', '--cpu-calibration', str(calibration),
                                '--disk-calibration', str(calibration)]
                result.append(dict(name=f'{stem}-{section}', command=command, output=str(output),
                                   dependency=str(calibration) if section == 'prefetch' else None))
    if 'transfers' in a.sections:
        output = a.output / 'synthetic-transfers'
        command = [sys.executable, str(root / 'characterize_transfers.py'), '--gpu', a.gpu,
                   '--prefix-lengths', *map(str, a.transfer_lengths), '--repeats', str(repeats),
                   '--warmup', str(warmup), '--disk-dir', str(a.disk_dir), '--disk-cache', a.disk_cache,
                   '--output', str(output)]
        result.append(dict(name='synthetic-transfers', command=command, output=str(output), dependency=None))
    return result


def resume_metadata(a, matrix):
    path = a.output / 'metadata.json'
    old = json.loads(path.read_text())
    signature = lambda j: (j['name'], j['command'], j['output'], j.get('dependency'))
    if old['phase'] != a.phase or list(map(signature, old['jobs'])) != list(map(signature, matrix)):
        raise ValueError('Resume requires exactly the original phase/matrix/options; use a new output for a different run.')
    old.setdefault('resume_times_utc', []).append(datetime.now(timezone.utc).isoformat())
    old.pop('finished_utc', None)
    old.pop('error', None)
    return old


def prepare_retry(job):
    """Keep complete child outputs, and preserve every partial attempt before retry."""
    output = Path(job['output'])
    path = output / 'metadata.json'
    if path.exists():
        status = json.loads(path.read_text()).get('status')
        if status in ('complete', 'complete_with_skips'):
            job.update(status=status, returncode=0)
            return False
    log = output.parent / (job['name'] + '.log')
    if output.exists() or log.exists():
        index = 1
        archived = output.with_name(output.name + f'.attempt-{index}')
        while archived.exists():
            index += 1
            archived = output.with_name(output.name + f'.attempt-{index}')
        if output.exists():
            output.rename(archived)
        else:
            archived.mkdir()
        if log.exists():
            log.rename(archived / 'console.log')
        job.setdefault('archived_attempts', []).append(str(archived))
    return True


def show_status(output):
    meta = json.loads((output / 'metadata.json').read_text())
    live = False
    lock_path = output / '.run.lock'
    if lock_path.exists():
        with lock_path.open('r') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                live = True
    print(f"Saved status: {meta['status']}; driver active: {'yes' if live else 'no'}")
    if meta['status'] == 'running' and not live:
        print('No suite lock is held: running metadata may be stale (legacy runs have no lock).')
    for job in meta['jobs']:
        print(f"  {job.get('status', 'pending'):22s} {job['name']}")
    return 0


def collect(a, matrix):
    path = a.output / 'metadata.json'
    meta = resume_metadata(a, matrix) if a.resume else dict(
        phase=a.phase, started_utc=datetime.now(timezone.utc).isoformat(), jobs=matrix)
    matrix = meta['jobs']
    meta.update(status='running', pid=os.getpid(), hostname=platform.node())
    save_json(path, meta)
    try:
        for job in matrix:
            if a.resume and not prepare_retry(job):
                print(f"Keeping {job['name']}: {job['status']}", flush=True)
                save_json(path, meta)
                continue
            dep = Path(job['dependency']) / 'metadata.json' if job['dependency'] else None
            if dep and (not dep.exists() or json.loads(dep.read_text())['status'] != 'complete'):
                job.update(status='dependency_failed')
                save_json(path, meta)
                continue
            print(f"Running {job['name']}", flush=True)
            # Keep console output visible and capture each job's diagnostics in its own log.
            job['status'] = 'running'
            save_json(path, meta)
            with (a.output / (job['name'] + '.log')).open('w') as log:
                proc = subprocess.Popen(job['command'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                try:
                    for line in proc.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                    code = proc.wait()
                except BaseException:
                    proc.terminate()
                    proc.wait()
                    raise
            result = Path(job['output']) / 'metadata.json'
            status = json.loads(result.read_text())['status'] if result.exists() else 'failed'
            job.update(returncode=code, status=status if code == 0 else 'failed')
            save_json(path, meta)
        statuses = {j['status'] for j in matrix}
        meta['status'] = ('complete' if statuses == {'complete'} else
                          'complete_with_skips' if statuses <= {'complete', 'complete_with_skips'} else 'partial_failure')
        return 0 if meta['status'] in ('complete', 'complete_with_skips') else 1
    except BaseException as exc:
        meta.update(status='failed', error=str(exc))
        raise
    finally:
        meta['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save_json(path, meta)


def main(argv=None):
    a = arguments(argv)
    if a.status:
        return show_status(a.output)
    matrix = jobs(a)
    if a.dry_run:
        print(json.dumps(matrix, indent=2))
        return 0
    if a.resume and not (a.output / 'metadata.json').exists():
        raise ValueError('--resume requires an existing suite metadata.json.')
    a.output.mkdir(parents=True, exist_ok=a.resume)
    with (a.output / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This suite already has an active driver; do not start a second copy.') from None
        return collect(a, matrix)


if __name__ == '__main__':
    raise SystemExit(main())
