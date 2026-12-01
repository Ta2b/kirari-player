"""Contrats CPU du comparateur de disposition TemporalFix."""

import unittest

import numpy as np

import tfix_conf_layout as bench


class ConfLayoutTests(unittest.TestCase):
    def test_padding_not_logical_and_hash_preserves_last_pixel(self):
        logical = np.arange(12, dtype='<f2').reshape(2, 1, 2, 3)
        physical = bench.pack(logical, 'hwc8')
        physical[..., 1:] = np.nan  # le padding de sortie n'est pas contractuel
        actual, padding = bench.logical_output(physical, logical.shape, 'hwc8')
        np.testing.assert_array_equal(actual, logical)
        self.assertEqual(padding['nonfinite'], 84)
        same = bench.bit_comparison(actual, logical)
        self.assertTrue(same['bit_identical'])
        physical[-1, -1, -1, 0] += 1
        actual, _ = bench.logical_output(physical, logical.shape, 'hwc8')
        self.assertEqual(bench.bit_comparison(actual, logical)['different_f16'], 1)
        self.assertNotEqual(bench.logical_hash(actual), bench.logical_hash(logical))

    def test_refuses_truncated_packed_binding(self):
        with self.assertRaises(ValueError):
            bench.logical_output(np.zeros(15, dtype='<f2'), (1, 1, 1, 2), 'hwc8')

    def test_relative_gate_protects_each_support(self):
        oracle = np.ones((2, 1, 20, 20), dtype=np.float32)
        base = oracle.astype('<f2')
        base[0] += .005
        candidate = base.copy()
        candidate[1] += .003
        reference = bench.quality(base, oracle)
        result = bench.quality(candidate, oracle)
        # Le minimum global (pire appui initial) reste inchangé.
        self.assertAlmostEqual(reference['global']['min_psnr_db'], result['global']['min_psnr_db'])
        self.assertFalse(bench.eligible(result, reference))
        self.assertTrue(bench.eligible(reference, reference))

    def test_gate_rejects_nonfinite_and_under_threshold(self):
        oracle = np.ones((2, 1, 2, 3), dtype=np.float32)
        for value in (np.nan, .98):
            output = np.full(oracle.shape, value, dtype='<f2')
            got = bench.quality(output, oracle)
            self.assertFalse(bench.eligible(got, None))

    def test_two_abba_pairs_and_minimal_speed_gain_on_both(self):
        self.assertEqual(bench.ABBA, ('A', 'B', 'B', 'A') * 2)
        rows = [{'candidate': kind, 'p50_ms': 1.0 if kind == 'A' else .94}
                for kind in bench.ABBA]
        self.assertTrue(bench.abba_summary(rows)['passes_5pct_both'])
        for row in rows[4:]:
            if row['candidate'] == 'B':
                row['p50_ms'] = .97
        self.assertFalse(bench.abba_summary(rows)['passes_5pct_both'])


if __name__ == '__main__':
    unittest.main()
