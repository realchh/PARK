"""Dependency-free checks for experiment selection and statistical reporting."""
import contextlib
import io
import unittest

from characterize import arguments, choose_gpu, main, matrix, quantile, summarize


class CharacterizationTests(unittest.TestCase):
    def test_matrix_and_dry_run(self):
        a = arguments(['--dry-run'])
        self.assertEqual(matrix(a)['measured_requests'], 1800)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(['--dry-run']), 0)
        self.assertIn('transformers-controlled-kv', output.getvalue())

    def test_selects_a6000_among_mixed_generations(self):
        devices = [{'uuid': 'GPU-p40', 'name': 'Tesla P40'},
                   {'uuid': 'GPU-v100', 'name': 'Tesla V100-PCIE-32GB'},
                   {'uuid': 'GPU-a6000', 'name': 'NVIDIA RTX A6000'}]
        self.assertEqual(choose_gpu(devices, 'auto')['uuid'], 'GPU-a6000')
        self.assertEqual(choose_gpu(devices, 'GPU-v100')['uuid'], 'GPU-v100')
        with self.assertRaises(RuntimeError):
            choose_gpu(devices + [devices[-1]], 'auto')

    def test_rejects_invalid_or_ambiguous_experiments(self):
        for options in [['--repeats', '0'], ['--prefix-lengths', '1024', '1024'],
                        ['--modes', 'cpu', 'cpu'], ['--modes', 'disk'], ['--gpu', '2']]:
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    arguments(options)

    def test_invalid_outputs_do_not_improve_latency_summary(self):
        rows = [dict(prefix_tokens=1024, mode='cpu', logits_close=valid,
                     token_match=valid, ttft_ms=value, restore_ms=value, forward_ms=value)
                for valid, value in [(True, 10), (True, 20), (False, 1)]]
        summary = summarize(rows)[0]
        self.assertEqual(summary['valid_samples'], 2)
        self.assertEqual(summary['ttft_ms_mean'], 15)
        self.assertAlmostEqual(summary['ttft_ms_p95'], 19.5)
        self.assertEqual(summary['argmax_mismatches'], 1)
        self.assertEqual(quantile([4], .95), 4)
        rows[0]['logits_close'] = rows[1]['logits_close'] = False
        self.assertIsNone(summarize(rows)[0]['ttft_ms_mean'])


if __name__ == '__main__':
    unittest.main()
