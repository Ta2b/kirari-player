from unittest import TestCase

import numpy as np

from order_oracle import audit, reductions


class OrderedSplat(TestCase):
    def test_collisions_explain_rounding_without_changing_weights(self):
        # L'ordre donné +grand, petit, -grand perd le petit produit FP32.
        values = np.array([[65504], [1], [-65504]], dtype=np.float16)
        weights = np.array([22000, 1, 22000], dtype=np.float32)
        dst = np.array([1, 1, 1], dtype=np.int64)
        keys = np.array([0, 8, 4], dtype=np.uint64)
        observed, ordered, oracle = reductions(dst, keys, weights, values, 3)
        self.assertEqual(float(observed[1, 0]), 0.0)
        self.assertGreater(float(ordered[1, 0]), 2e-5)
        np.testing.assert_array_equal(ordered, oracle)
        self.assertEqual(float(ordered[0, -1]), 0.0)
        self.assertEqual(float(ordered[2, -1]), 0.0)
        order = [2, 0, 1]
        self.assertEqual(audit(dst, keys, weights, values, 3)['changed_words'], 1)
        self.assertEqual(audit(dst[order], keys[order], weights[order], values[order], 3)['changed_words'], 0)

    def test_overflow_and_dense_buckets_are_counted_at_stock_boundaries(self):
        dst = np.repeat(np.arange(3, dtype=np.int64), [12, 13, 129])
        keys = np.arange(len(dst), dtype=np.uint64)
        vals = np.ones((len(dst), 2), dtype=np.float16)
        weights = np.ones(len(dst), dtype=np.float32)
        result = audit(dst, keys, weights, vals, 4)
        self.assertEqual(result['destinations'], {'empty': 1, 'slots': 1, 'overflow': 1, 'dense': 1})
        self.assertEqual(result['changed_words'], 0)

    def test_rejects_duplicate_corner_and_nonfinite_weights(self):
        dst = np.zeros(2, dtype=np.int64)
        keys = np.zeros(2, dtype=np.uint64)
        values = np.ones((2, 1), dtype=np.float16)
        with self.assertRaisesRegex(ValueError, 'coin'):
            audit(dst, keys, np.ones(2, dtype=np.float32), values, 1)
        with self.assertRaisesRegex(ValueError, 'poids'):
            audit(dst, np.array([0, 1], dtype=np.uint64), np.array([1, np.nan], dtype=np.float32), values, 1)
