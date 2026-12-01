#!/usr/bin/env python3
"""Invariants CPU des entrées synthétiques, sans imports CUDA ni poids."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from gmfss_canary_source import ROLES, pixels, write_triplet


class CanarySourceTests(unittest.TestCase):
    def test_exact_layout_and_values(self):
        for role in ROLES:
            p = pixels(role, 1, 82, 120)
            self.assertEqual(p.shape, (3, 82, 120))
            self.assertEqual(p.dtype.str, '<f2')
            self.assertTrue(p.flags.c_contiguous)
            self.assertTrue(np.isfinite(p).all())
            self.assertGreaterEqual(float(p.min()), 0)
            self.assertLessEqual(float(p.max()), 1)

    def test_independent_cases_and_motion(self):
        a, b = ROLES
        frames = [[pixels(role, t, 82, 120) for t in range(3)] for role in (a, b)]
        self.assertFalse(np.array_equal(frames[0][0], frames[1][0]))
        for f in frames:
            self.assertGreater(np.count_nonzero(f[0] != f[1]), 100)
            self.assertGreater(np.count_nonzero(f[1] != f[2]), 100)
        # L'occlusion laisse un arrière-plan immobile loin du rectangle.
        self.assertTrue(np.array_equal(frames[1][0][:, 0, :], frames[1][1][:, 0, :]))

    def test_receipt_reproducible_and_never_reuses_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / label for label in ('a', 'b'))
            ra, rb = (write_triplet(d, ROLES[0], 82, 120) for d in (a, b))
            self.assertEqual(ra, rb)
            self.assertEqual(len(ra['frames']), 3)
            self.assertEqual([x['bytes'] for x in ra['frames']], [3 * 82 * 120 * 2] * 3)
            with self.assertRaises(FileExistsError):
                write_triplet(a, ROLES[0], 82, 120)


if __name__ == '__main__':
    unittest.main()
