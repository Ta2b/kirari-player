import unittest

import numpy as np

from qualify_trt_batch import compare_instants


class BatchWitnessTest(unittest.TestCase):
    def test_a_better_aggregate_cannot_hide_a_worse_instant(self):
        oracle = np.zeros((2, 1, 1, 4), dtype=np.float64)
        serial = np.asarray([.001, .003]).reshape(2, 1, 1, 1) * np.ones_like(oracle)
        batch = np.asarray([.0015, .0025]).reshape(2, 1, 1, 1) * np.ones_like(oracle)
        proof = compare_instants(serial, batch, oracle, ((0, 1),))
        self.assertGreater(proof['batch']['min_psnr_db'], proof['serial']['min_psnr_db'])
        self.assertFalse(proof['instants'][0]['eligible'])
        self.assertFalse(proof['eligible'])

    def test_identical_values_are_accepted(self):
        oracle = np.zeros((2, 1, 1, 4), dtype=np.float64)
        serial = np.full_like(oracle, .001)
        proof = compare_instants(serial, serial.copy(), oracle, ((0, 1),))
        self.assertTrue(proof['logical_bit_equal'])
        self.assertTrue(proof['eligible'])


if __name__ == '__main__':
    unittest.main()
