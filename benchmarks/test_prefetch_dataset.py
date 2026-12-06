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

    def test_new_token_fields_follow_growth_and_shrink_not_provider_misses(self):
        fields = ['time', 'kind', 'sid', 'append_tokens', 'input_tokens', 'output_tokens',
                  'cache_tokens', 'shrinks_to', 'signal_truth', 'prefill_tokens', 'provider_cached_tokens']
        # First request may already have provider hits. Ordinary growth uses previous
        # post-round size; shrinking history uses the provider count instead.
        rows = [dict(zip(fields, row)) for row in [
            [0, 'request', 's', 1100, 1000, 100, 1100, '', '', 1000, 900],
            [1, 'request', 's', 200, 1200, 100, 1300, '', '', 100, 800],
            [2, 'request', 's', 0, 500, 100, 600, 500, '', 100, 400]]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'events.csv'
            def write():
                with path.open('w', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    w.writerows(rows)
            write()
            extension = audit(path)['token_accounting_extension']
            self.assertTrue(extension['present'])
            self.assertEqual(extension['requests'], 3)
            self.assertEqual(extension['prefill_formula_chronological_mismatches'], 0)
            self.assertEqual(extension['prefill_plus_provider_cached_differs_from_input'], 2)
            rows[1]['provider_cached_tokens'] = 1300
            write()
            self.assertEqual(audit(path)['token_accounting_extension']['provider_cached_exceeds_input'], 1)


if __name__ == '__main__':
    unittest.main()
