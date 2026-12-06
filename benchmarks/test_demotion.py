"""Dependency-free checks of demotion experiment isolation and reporting."""
import contextlib
import io
import unittest

from characterize_demotion import arguments, main, plan, summary, trials


class DemotionTests(unittest.TestCase):
    def test_default_sample_accounting(self):
        a = arguments([])
        experiment = plan(a)
        self.assertEqual(experiment['fresh_processes'], 60)
        self.assertEqual(experiment['first_observations'], 60)
        self.assertEqual(experiment['steady_observations'], 3000)
        self.assertEqual(experiment['warmup_observations'], 180)
        self.assertEqual(trials(a)[0], ('first', 0))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['--dry-run']), 0)

    def test_rejects_nonisolated_workers_and_invalid_matrix(self):
        for options in [['--_worker'], ['--processes', '0'], ['--warmup', '-1'],
                        ['--prefix-lengths', '1024', '1024'], ['--conditions', 'allocate', 'allocate']]:
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    arguments(options)

    def test_first_steady_warmup_and_failed_samples_are_separate(self):
        rows = []
        for replicate in range(2):
            for phase, value, valid in [('first', 100, True), ('warmup', 999, True),
                                        ('steady', 10, True), ('steady', 1, False)]:
                rows.append(dict(prefix_tokens=1024, condition='copy_reused', phase=phase,
                                 replicate=replicate, allocation_ms=None, copy_ms=value,
                                 total_ms=value, valid=valid))
        pooled = {x['phase']: x for x in summary(rows)}
        self.assertEqual(set(pooled), {'first', 'steady'})
        self.assertEqual(pooled['first']['copy_ms_mean'], 100)
        self.assertEqual(pooled['steady']['copy_ms_mean'], 10)
        self.assertEqual(pooled['steady']['samples'], 4)
        self.assertEqual(pooled['steady']['valid_samples'], 2)
        self.assertIsNone(pooled['steady']['allocation_ms_mean'])
        self.assertEqual(len(summary(rows, by_process=True)), 4)


if __name__ == '__main__':
    unittest.main()
