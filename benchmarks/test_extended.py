"""Checks for context isolation, supported boundaries, and transfer feasibility."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from characterize import configure_context
from characterize_prefetch import arguments as prefetch_arguments, calibration
from characterize_demotion import MODEL_COMMIT
from characterize_transfers import capacity_reason, kv_bytes
from run_extended import arguments, jobs, prepare_retry, resume_metadata, show_status


class ExtendedTests(unittest.TestCase):
    def test_yarn_preserves_original_context_and_sets_effective_limit(self):
        config = SimpleNamespace(model_type='qwen2', max_position_embeddings=32768,
                                 rope_scaling=None, hidden_size=3584, num_hidden_layers=28,
                                 num_key_value_heads=4, num_attention_heads=28)
        self.assertIs(configure_context(config, 'native'), config)
        self.assertIsNone(config.rope_scaling)
        configure_context(config, 'yarn-128k')
        self.assertEqual(config.max_position_embeddings, 131072)
        self.assertEqual(config.rope_scaling['original_max_position_embeddings'], 32768)
        self.assertEqual(config.rope_scaling['factor'], 4.0)
        self.assertIsNone(config.sliding_window)
        with self.assertRaises(ValueError):
            configure_context(config, 'yarn-128k')

    def test_disabled_window_avoids_dense_boundary_mask_without_changing_attention(self):
        try:
            import torch
            from transformers import Qwen2Config, Qwen2ForCausalLM
            from transformers.modeling_attn_mask_utils import AttentionMaskConverter
        except ImportError:
            self.skipTest('Pinned ML environment required for attention regression check.')
        # Shape-only reproduction at the exact failed length; no 32 GiB allocation.
        x = torch.empty((1, 131072, 1), device='meta')
        check = AttentionMaskConverter._ignore_causal_mask_sdpa
        self.assertFalse(check(None, x, 0, sliding_window=131072, is_training=False))
        self.assertTrue(check(None, x, 0, sliding_window=None, is_training=False))
        # Tiny real model at an equivalent window boundary: same weights and
        # full causal attention with explicit mask versus SDPA is_causal.
        torch.manual_seed(1)
        config = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=16, sliding_window=16,
                             use_sliding_window=False)
        config._attn_implementation = 'sdpa'
        model = Qwen2ForCausalLM(config).eval()
        ids = torch.arange(16).reshape(1, -1)
        with torch.inference_mode():
            old = model(ids, use_cache=False).logits
            model.config.sliding_window = None
            new = model(ids, use_cache=False).logits
            prefix = model(ids[:, :12], use_cache=True)
            reused = model(ids[:, 12:], past_key_values=prefix.past_key_values).logits
        torch.testing.assert_close(old, new, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(new[:, 12:], reused, rtol=1e-5, atol=1e-6)

    def test_prefetch_cannot_mix_native_and_yarn_series(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = dict(status='complete', model_commit=MODEL_COMMIT,
                        arguments=dict(context='yarn-128k', model='Qwen/Qwen2.5-Coder-7B',
                                       dtype='float16', suffix_length=256))
            (root / 'metadata.json').write_text(json.dumps(meta))
            (root / 'summary.json').write_text(json.dumps([
                dict(prefix_tokens=1024, mode='cpu', samples=2, valid_samples=2, restore_ms_p95=9)]))
            a = prefetch_arguments(['--prefix-lengths', '1024', '--cpu-calibration', tmp])
            with self.assertRaisesRegex(ValueError, 'context mismatch'):
                calibration(a)
            a.context = 'yarn-128k'
            self.assertEqual(calibration(a)[0]['cpu', 1024], 9)

    def test_capacity_does_not_label_impossible_sizes_as_measured(self):
        gib = 2**30
        self.assertEqual(kv_bytes(131072), 7 * gib)
        self.assertEqual(kv_bytes(1048576), 56 * gib)
        self.assertIsNone(capacity_reason(7*gib, 48*gib, 128*gib, 100*gib))
        self.assertIn('GPU', capacity_reason(56*gib, 48*gib, 512*gib, 100*gib))
        self.assertIn('Host', capacity_reason(28*gib, 48*gib, 64*gib, 100*gib))

    def test_driver_preserves_individual_calibration_dependencies(self):
        a = arguments(['--output', '/tmp/extended-test', '--disk-dir', '/tmp/cache-test'])
        matrix = jobs(a)
        prefetch = next(j for j in matrix if j['name'] == 'yarn-128k-130816-prefetch')
        self.assertEqual(prefetch['dependency'], '/tmp/extended-test/yarn-128k-130816-inference')
        self.assertIn('--disk-calibration', prefetch['command'])
        self.assertIn('yarn-128k', prefetch['command'])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            arguments(['--output', '/tmp/x', '--disk-dir', '/tmp/y', '--yarn-lengths', '131072'])

    def test_resume_preserves_success_and_archives_incomplete_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'case'
            output.mkdir()
            meta = output / 'metadata.json'
            meta.write_text(json.dumps(dict(status='complete')))
            job = dict(name='case', output=str(output))
            self.assertFalse(prepare_retry(job))
            self.assertTrue(meta.exists())
            meta.write_text(json.dumps(dict(status='interrupted')))
            log = Path(tmp) / 'case.log'
            log.write_text('partial diagnostics')
            self.assertTrue(prepare_retry(job))
            self.assertFalse(output.exists())
            archived = Path(job['archived_attempts'][0])
            self.assertEqual((archived / 'console.log').read_text(), 'partial diagnostics')
            self.assertEqual(json.loads((archived / 'metadata.json').read_text())['status'], 'interrupted')

    def test_resume_rejects_different_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = arguments(['--output', tmp, '--disk-dir', '/tmp/disk'])
            matrix = jobs(a)
            (Path(tmp) / 'metadata.json').write_text(json.dumps(dict(phase='smoke', jobs=matrix)))
            self.assertIn('resume_times_utc', resume_metadata(a, matrix))
            a.phase = 'full'
            with self.assertRaisesRegex(ValueError, 'original phase'):
                resume_metadata(a, jobs(a))

    def test_status_detects_live_driver_lock(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'metadata.json').write_text(json.dumps(dict(status='running', jobs=[])))
            with (root / '.run.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    show_status(root)
                self.assertIn('driver active: yes', output.getvalue())
            with contextlib.redirect_stdout(io.StringIO()) as output:
                show_status(root)
            self.assertIn('driver active: no', output.getvalue())


if __name__ == '__main__':
    unittest.main()
