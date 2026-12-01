"""Petites régressions de garde, alignement et ABBA ; aucune commande GPU."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from partition_driver import alignment, compare_words, gate, mem_report, parse_batches, quality, summarize_timing, timing_allowed, timing_inputs_complete


def fake_abba(path, degraded_tail=False, wrong_order=False):
    rows = []
    for cycle in range(2):
        for window in range(4):
            selected = ((window in (1, 2)) != (cycle == 1))
            lane = 'parallel' if selected else 'baseline'
            for i in range(30):
                time = .09 if selected else .1
                if selected and degraded_tail and i == 29:
                    time = .20
                if wrong_order and cycle == window == i == 0:
                    lane = 'parallel'
                rows.append(f'sample,{lane},{cycle},{window},{i},{time}')
    path.write_text('\n'.join(rows)+'\n')


class DriverTests(unittest.TestCase):
    def test_quality_role_and_support_gate(self):
        for role, channels in (('bloc2', 11), ('conf', 1)):
            oracle = np.ones((6, channels, 3, 4), np.float32)
            ref = (oracle + .001).astype(np.float16)
            baseline = quality(role, ref, oracle)
            self.assertTrue(gate(role, baseline))
            self.assertTrue(gate(role, quality(role, ref.copy(), oracle), baseline))
            trial = ref.copy(); trial[-1, 0, 0, 0] = np.float16(1.2)
            self.assertFalse(gate(role, quality(role, trial, oracle), baseline))
            trial = ref.copy(); trial[-1, 0, 0, 0] = np.nan
            self.assertFalse(gate(role, quality(role, trial, oracle), baseline))

    def test_alignment(self):
        self.assertTrue(alignment('bloc2', 3)['input']['all_direct_256_aligned'])
        self.assertFalse(alignment('bloc2', 3)['output']['all_direct_256_aligned'])
        self.assertTrue(alignment('conf', 2)['input']['all_direct_256_aligned'])
        self.assertTrue(alignment('conf', 2)['output']['all_direct_256_aligned'])
        self.assertFalse(alignment('conf', 1)['output']['all_direct_256_aligned'])

    def test_timing_order_p99(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'timing.log'
            fake_abba(p)
            self.assertTrue(summarize_timing(p, 'parallel')['eligible'])
            fake_abba(p, degraded_tail=True)
            report = summarize_timing(p, 'parallel')
            self.assertFalse(report['eligible'])
            self.assertTrue(all(x['gains_pct']['p50'] >= 5 and x['gains_pct']['p95'] >= 5 for x in report['rounds']))
            fake_abba(p, wrong_order=True)
            with self.assertRaises(RuntimeError):
                summarize_timing(p, 'parallel')

    def test_memory_phases(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'memory.log'
            p.write_text('memory,before,100,200\nmemory,baseline,80,200\nmemory,partition,50,200\nmemory,captured,40,200\n')
            self.assertEqual(mem_report(p)['baseline_increment_bytes'], 20)
            self.assertEqual(mem_report(p)['partition_second_increment_bytes'], 30)
            self.assertEqual(mem_report(p)['both_graphs_increment_bytes'], 10)

    def test_words_and_batches(self):
        x = np.asarray([0, 1], np.float16); y = np.asarray([-0.0, 1], np.float16)
        self.assertEqual(compare_words(x, y)['changed_words'], 1)
        self.assertEqual(compare_words(x, x.copy())['changed_words'], 0)
        self.assertEqual(parse_batches('3,2,1'), (3, 2, 1))
        for bad in ('6', '1,1', '', '0'):
            with self.assertRaises(ValueError):
                parse_batches(bad)

    def test_no_timing_on_red_or_missing_parity(self):
        self.assertFalse(timing_allowed([]))
        self.assertFalse(timing_allowed([{'eligible': True}, {'eligible': False}]))
        self.assertTrue(timing_allowed([{'eligible': True}, {'eligible': True}]))

    def test_timing_resume_rejects_incomplete_duplicate_or_red_matrix(self):
        proof = {'cases': {'bloc2': [{'case': 'real'}], 'conf': [{'case': 'mire'}]}}
        a = {'role': 'bloc2', 'batch': 3, 'case': 'real', 'eligible': True}
        b = {'role': 'conf', 'batch': 3, 'case': 'mire', 'eligible': True}
        self.assertTrue(timing_inputs_complete(proof, (3,), [a, b]))
        self.assertFalse(timing_inputs_complete(proof, (3,), [a]))
        self.assertFalse(timing_inputs_complete(proof, (3,), [a, b, b]))
        self.assertFalse(timing_inputs_complete(proof, (3, 2), [a, b]))
        self.assertFalse(timing_inputs_complete(proof, (3,), [a, {**b, 'eligible': False}]))


if __name__ == '__main__':
    unittest.main()
