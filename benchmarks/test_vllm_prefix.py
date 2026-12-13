import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from characterize_demotion import save_csv
from run_vllm_prefix import summarize


class PrefixSummaryTests(unittest.TestCase):
    def test_percentiles_include_only_validated_pairs(self):
        rows = {1024: [
            {'passed': True, 'cold': {'ttft_ms': 100},
             'warm': {'ttft_ms': 10, 'cached_tokens': 1024}},
            {'passed': True, 'cold': {'ttft_ms': 200},
             'warm': {'ttft_ms': 30, 'cached_tokens': 512}},
            {'passed': False, 'cold': {'ttft_ms': 10, 'cached_tokens': 1024},
             'warm': {'ttft_ms': 5, 'cached_tokens': 1024}},
            {'passed': False, 'cold': {'ttft_ms': 1000},
             'warm': {'ttft_ms': 2000, 'cached_tokens': 0}},
        ]}
        row, = summarize(rows)

        self.assertEqual((row['pairs'], row['valid_pairs'], row['full_hit_pairs']), (4, 2, 2))
        self.assertEqual((row['cold_ttft_p50_ms'], row['cold_ttft_p95_ms']), (150, 195))
        self.assertEqual((row['warm_ttft_p50_ms'], row['warm_ttft_p95_ms']), (20, 29))

    def test_all_failed_pairs_leave_percentiles_blank_in_csv(self):
        rows = {1024: [{'passed': False, 'cold': {'ttft_ms': 100},
                        'warm': {'ttft_ms': 90, 'cached_tokens': 0}}]}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'summary.csv'
            save_csv(path, summarize(rows))
            with path.open(newline='') as handle:
                row, = csv.DictReader(handle)

        self.assertEqual((row['pairs'], row['valid_pairs'], row['full_hit_pairs']), ('1', '0', '0'))
        self.assertEqual([row[f'{kind}_ttft_p{p}_ms'] for kind in ('cold', 'warm') for p in (50, 95)],
                         ['', '', '', ''])


if __name__ == '__main__':
    unittest.main()
