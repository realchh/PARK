"""Read context-specific cost points from the completed hardware suite."""
import csv
import hashlib
import json
import math
from statistics import median


PROFILES = ('legacy', 'native', 'yarn-128k')
EXTENDED_POINTS = {'native': (24576, 32512),
                   'yarn-128k': (16384, 32512, 49152, 65536, 98304, 130816)}
MODEL_FIELDS = ('model_type', 'hidden_size', 'num_hidden_layers', 'num_key_value_heads',
                'num_attention_heads', 'rope_theta', 'rope_scaling', 'max_position_embeddings',
                'use_sliding_window', 'sliding_window')


def extended_points(root, context, legacy_metadata=None):
    """Return measured curves, source hashes and the reference configuration."""
    suite = root / 'extended-full-01'
    hashes = {}

    def read(directory, name):
        path = directory / name
        data = path.read_bytes()
        hashes.setdefault(str(directory.relative_to(root)), {})[name] = hashlib.sha256(data).hexdigest()
        return data.decode()

    def rows(directory, **match):
        return [r for r in csv.DictReader(read(directory, 'summary.csv').splitlines())
                if all(r[k] == value for k, value in match.items())]

    def exactly_one(records, description):
        records = list(records)
        if len(records) != 1:
            raise ValueError(f'Expected one calibration row for {description}.')
        return records[0]

    def gpu(meta):
        return (meta.get('selected_gpu') or meta['gpu'])['uuid']

    def layout(meta):
        cfg = meta['model_config']
        return [cfg.get(field) for field in MODEL_FIELDS]

    def timing(value, description):
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid timing for {description}.')
        return value

    metadata = json.loads(read(suite, 'metadata.json'))
    if metadata['status'] not in ('complete', 'complete_with_skips') or metadata['phase'] != 'full':
        raise ValueError(f'Extended calibration requires a completed full suite: {suite}')
    jobs = {j['name']: j for j in metadata['jobs']}
    vertices = {name: {} for name in ('recompute', 'cpu', 'disk', 'demote', 'write')}
    reference = legacy_metadata
    for tokens in EXTENDED_POINTS[context]:
        sources = {}
        for stage in ('inference', 'prefetch', 'demotion'):
            job = f'{context}-{tokens}-{stage}'
            directory = suite / job
            if jobs.get(job, {}).get('status') != 'complete':
                raise ValueError(f'Missing or incomplete calibration job: {job}')
            meta = json.loads(read(directory, 'metadata.json'))
            if meta['status'] != 'complete':
                raise ValueError(f'Incomplete calibration: {job}')
            args = meta['arguments']
            if args['context'] != context or args['prefix_lengths'] != [tokens]:
                raise ValueError(f'Context or prefix mismatch: {job}')
            if reference is None:
                reference = meta
            base_args = reference['arguments']
            if (gpu(meta) != gpu(reference) or args['model'] != base_args['model']
                    or args['dtype'] != base_args['dtype'] or args['dtype'] not in ('float16', 'bfloat16')
                    or meta.get('model_commit', args['revision']) != reference['model_commit']):
                raise ValueError(f'Model, GPU, or dtype mismatch: {job}')
            if stage != 'demotion':
                cfg = meta['model_config']
                if (layout(meta) != layout(reference) or args['disk_cache'] != 'fadvise'
                        or args['suffix_length'] != base_args['suffix_length']
                        or tokens + args['suffix_length'] > cfg['max_position_embeddings']):
                    raise ValueError(f'Layout, suffix, or disk cache mismatch: {job}')
                rope = cfg.get('rope_scaling')
                if cfg['use_sliding_window'] or (context == 'native' and rope is not None) or (
                    context == 'yarn-128k' and (not rope or rope.get('rope_type') != 'yarn'
                                               or rope.get('factor') != 4.0
                                               or rope.get('original_max_position_embeddings') != 32768)
                ):
                    raise ValueError(f'Unexpected attention configuration: {job}')
            sources[stage] = (directory, meta)

        inference, inference_meta = sources['inference']
        summary = json.loads(read(inference, 'summary.json'))
        measured = {}
        expected = inference_meta['arguments']['batches'] * inference_meta['arguments']['repeats']
        for mode in ('recompute', 'gpu'):
            r = exactly_one((r for r in summary if r['prefix_tokens'] == tokens and r['mode'] == mode),
                            f'{inference.name}/{mode}')
            if r['samples'] != expected or r['samples'] != r['valid_samples'] or r['argmax_mismatches']:
                raise ValueError(f'Invalid inference samples: {inference.name}/{mode}')
            measured[mode] = timing(r['ttft_ms_median'], f'{inference.name}/{mode}')
        vertices['recompute'][tokens] = max(0., measured['recompute'] - measured['gpu'])

        prefetch, prefetch_meta = sources['prefetch']
        inference_hashes = hashes[str(inference.relative_to(root))]
        expected = prefetch_meta['arguments']['batches'] * prefetch_meta['arguments']['repeats']
        for tier in ('cpu', 'disk'):
            ref = prefetch_meta['calibration'][tier]
            if any(ref[f'{kind}_sha256'] != inference_hashes[f'{kind}.json']
                   for kind in ('summary', 'metadata')):
                raise ValueError(f'Prefetch reference hash mismatch: {prefetch.name}/{tier}')
            r = exactly_one((r for r in rows(prefetch, prefix_tokens=str(tokens), tier=tier)
                             if float(r['lead_multiplier']) == 0), f'{prefetch.name}/{tier}')
            if int(r['samples']) != expected or r['samples'] != r['usable_samples'] or int(r['token_mismatches']):
                raise ValueError(f'Invalid zero-lead samples: {prefetch.name}/{tier}')
            vertices[tier][tokens] = timing(r['signal_to_ready_ms_median'], f'{prefetch.name}/{tier}')

        demotion, demotion_meta = sources['demotion']
        processes = demotion_meta['arguments']['processes']
        r = exactly_one(rows(demotion, prefix_tokens=str(tokens), condition='copy_reused', phase='steady'),
                        demotion.name)
        if (int(r['samples']) != processes * demotion_meta['arguments']['repeats']
                or r['samples'] != r['valid_samples'] or int(r['processes']) != processes):
            raise ValueError(f'Invalid pooled demotion samples: {demotion.name}')
        for replicate in range(processes):
            worker = demotion / 'workers' / f'{tokens}-copy_reused-{replicate}'
            meta = json.loads(read(worker, 'metadata.json'))
            if (meta['status'] != 'complete' or layout(meta) != layout(reference)
                    or meta['model_commit'] != reference['model_commit'] or gpu(meta) != gpu(reference)
                    or meta['context'] != context or meta['prefix_tokens'] != tokens):
                raise ValueError(f'Demotion worker configuration mismatch: {worker}')
        vertices['demote'][tokens] = timing(r['copy_ms_median'], demotion.name)

        writes = [timing(r['disk_write_fsync_ms'], inference.name)
                  for r in json.loads(read(inference, 'preparation.json'))
                  if r['mode'] == 'disk' and r['prefix_tokens'] == tokens]
        if len(writes) != inference_meta['arguments']['batches']:
            raise ValueError(f'Incomplete SSD write setup times: {inference.name}')
        vertices['write'][tokens] = median(writes)
    return vertices, hashes, reference
