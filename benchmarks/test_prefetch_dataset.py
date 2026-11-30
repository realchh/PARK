import csv
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from audit_events import audit
from characterize_prefetch import arguments, calibration, plan, summarize
from characterize_demotion import MODEL_COMMIT


class PrefetchDatasetTests(unittest.TestCase):
    def test_prefetch_uses_measured_calibration_and_rejects_mismatched_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'cpu-gpu-01'
            directory.mkdir()
            metadata = {'status': 'complete', 'model_commit': MODEL_COMMIT,
                        'arguments': {'model': 'Qwen/Qwen2.5-Coder-7B', 'dtype': 'float16', 'suffix_length': 256},
                        'selected_gpu': {'uuid': 'GPU-test'}}
            (directory / 'metadata.json').write_text(json.dumps(metadata))
            (directory / 'summary.json').write_text(json.dumps([
                dict(prefix_tokens=1024, mode='cpu', samples=150, valid_samples=150,
                     restore_ms_p95=8., restore_ms_median=7.)]))
            a = arguments(['--prefix-lengths', '1024', '--calibration-root', tmp])
            self.assertEqual(plan(a)['lead_times_ms'][0]['leads_ms'], [0, 4, 8, 16])
            with self.assertRaises(ValueError):
                calibration(a, 'GPU-other')
            metadata['model_commit'] = 'different'
            (directory / 'metadata.json').write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                calibration(a)

    def test_late_arrivals_cannot_improve_reported_prefetch_latency(self):
        rows = []
        for late, value in [(False, 10.), (True, 1.)]:
            row = dict(prefix_tokens=1024, tier='cpu', lead_multiplier=1., phase='measured',
                       logits_close=True, arrival_timing_valid=not late, token_match=True,
                       ready_before_request=True)
            row.update({metric: value for metric in ['ttft_ms', 'residual_restore_ms', 'ready_hold_ms',
                        'ready_hold_mib_s', 'actual_lead_ms', 'signal_to_ready_ms', 'restore_ms', 'arrival_lateness_ms']})
            rows.append(row)
        result = summarize(rows)[0]
        self.assertEqual(result['samples'], 2)
        self.assertEqual(result['usable_samples'], 1)
        self.assertEqual(result['late_arrivals'], 1)
        self.assertEqual(result['ttft_ms_median'], 10.)

    def test_zip_audit_handles_metadata_shrinks_and_unmatched_typing(self):
        columns = ['time', 'kind', 'sid', 'append_tokens', 'input_tokens', 'output_tokens',
                   'cache_tokens', 'shrinks_to', 'signal_truth']
        rows = [[0, 'request', 'a', 1500, 1400, 100, 1500, '', ''],
                [1, 'typing', 'a', 0, '', '', '', '', 'true'],
                [2, 'request', 'a', 0, 900, 100, 1000, 900, ''],
                [3, 'typing', 'a', 0, '', '', '', '', 'false']]
        with tempfile.TemporaryDirectory() as tmp:
            csvpath = Path(tmp)/'events.csv'
            with csvpath.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(columns)
                writer.writerows(rows)
            archivepath = Path(tmp)/'events.zip'
            with zipfile.ZipFile(archivepath, 'w') as z:
                z.write(csvpath, 'events.csv')
                z.writestr('__MACOSX/._events.csv', b'\xff')
            report = audit(archivepath)
            self.assertEqual(report['events'], 4)
            self.assertEqual(report['shrink_markers'], 1)
            self.assertEqual(report['post_round_cache_decreases'], 1)
            self.assertEqual(report['typing_to_next_request_s']['median'], 1.)
            self.assertEqual(report['typing_without_later_request'], 1)
            self.assertEqual(report['cache_equals_input_plus_output_mismatches'], 0)
            self.assertEqual(report['chronological_growth_mismatches'], 0)
            self.assertEqual(report['shrink_target_vs_logical_prefix_differences'], 1)


if __name__ == '__main__':
    unittest.main()
