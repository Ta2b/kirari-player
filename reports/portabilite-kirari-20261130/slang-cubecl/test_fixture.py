import math
import tempfile
import unittest
from pathlib import Path

import fixture


class FixtureTest(unittest.TestCase):
    def test_zero_padding_and_channel_layout(self):
        # Un pixel, deux canaux. Seuls les coefficients centraux sont utiles.
        w = [500.0] * 36
        for co, ci, value in [(0, 0, 2), (0, 1, 3), (1, 0, -1), (1, 1, 4)]:
            w[(co * 2 + ci) * 9 + 4] = value
        self.assertEqual(fixture.convolve([2, 5], w, [1, -2], 1, 1, 2), [20, 16])

    def test_warp_border_and_fractional_weights(self):
        image = [0, 2, 4, 6]
        flow = [-10, -10, -0.5, 0.5, 0.5, -0.5, 10, 10]
        self.assertEqual(fixture.warp(image, flow, 2, 2, 1), [0, 3, 3, 6])

    def test_blend_negative_and_extreme_weights(self):
        self.assertEqual(fixture.blend([-8., 8., -8.], [4., 4., 4.], [0., 1., .5], 1),
                         [-1., 4., 1.5])

    def test_fixture_integrity_and_child_output_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = fixture.generate(root, 5, 3, 2)
            self.assertEqual(metadata["count"], 30)
            self.assertEqual(metadata["layout"]["flow"], [30, 30])
            for op in fixture.OPS:
                (root / f"{op}.out.f32").write_bytes((root / f"{op}.ref.f32").read_bytes())
            self.assertTrue(fixture.check(root, root)["pass"])
            values = fixture.read_f32(root / "warp.out.f32")
            values[0] = math.nan
            fixture.write_f32(root / "warp.out.f32", values)
            self.assertFalse(fixture.check(root, root)["pass"])


if __name__ == "__main__":
    unittest.main()
