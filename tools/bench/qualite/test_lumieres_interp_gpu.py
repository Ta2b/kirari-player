"""Contrats CPU du banc de lueurs sur synthèses (sans lancer le lecteur)."""
import unittest

from lumieres_interp_gpu import classify_synthetic, motion_gate


class SyntheticPairTest(unittest.TestCase):
    def test_pair_with_real_pts_and_fraction(self):
        row = {"pts_us": 52_000, "t_num": 1, "t_den": 4, "left": 5, "right": 6}
        pair = classify_synthetic(row, [0, 42_000, 84_000], [0, 0, 55])
        self.assertEqual(pair["amplitudes"], [0, 55])
        self.assertEqual(pair["source_left_index"], 1)
        self.assertFalse(pair["both_quiet"])

    def test_fraction_must_match_pts(self):
        row = {"pts_us": 70_000, "t_num": 1, "t_den": 4, "left": 5, "right": 6}
        with self.assertRaises(ValueError):
            classify_synthetic(row, [0, 42_000, 84_000], [0, 0, 55])

    def test_same_source_twice_is_not_an_interpolated_pair(self):
        row = {"pts_us": 52_000, "t_num": 1, "t_den": 4, "left": 5, "right": 5}
        with self.assertRaises(ValueError):
            classify_synthetic(row, [0, 42_000, 84_000], [0, 0, 55])


class MotionGateTest(unittest.TestCase):
    def setUp(self):
        self.guided = [self.sample(26, False)] + [self.sample(i, True) for i in range(29, 34)]
        self.control = [self.sample(i, True) for i in range(29, 34)]
        self.comparisons = [self.with_render(row) for row in self.guided]
        self.control_comparisons = [self.with_render(row) for row in self.control]

    @staticmethod
    def sample(index, quiet):
        return {"pts_us": index * 42_000 + 21_000, "source_left_index": index,
                "both_quiet": quiet, "effect_where": "écran",
                "sure_percent_rounded": 0 if quiet else 4}

    @staticmethod
    def with_render(row):
        return {**row, "halo_roi": {"p95": 0.0, "p99.9": 0.0,
                                    "share_over_1": 0.0 if row["both_quiet"] else 0.1}}

    def gate(self, route="screen"):
        return motion_gate(route, self.guided, self.control, self.comparisons, self.control_comparisons)

    def test_positive_and_negative(self):
        self.assertTrue(self.gate()["valid"])

    def test_prewarp_summary_not_a_synthesis_mask(self):
        for row in self.guided + self.control:
            row.update(effect_where="grade avant le warp", sure_percent_rounded=None)
        self.assertTrue(self.gate("prewarp")["valid"])

    def test_screen_leak_even_without_matching_capture(self):
        self.guided.append(self.sample(34, True))
        self.guided[-1]["sure_percent_rounded"] = 4
        self.assertEqual(self.gate()["screen_mask_leaks_pts"], [self.guided[-1]["pts_us"]])
        self.assertFalse(self.gate()["valid"])

    def test_disabled_guidance_cannot_pass(self):
        self.comparisons[0]["halo_roi"]["share_over_1"] = 0.0
        self.assertFalse(self.gate()["valid"])

    def test_tail_residual_cannot_pass(self):
        self.comparisons[-1]["halo_roi"]["p99.9"] = 1.1
        self.assertFalse(self.gate()["valid"])

    def test_duplicate_pts_cannot_replace_missing_control(self):
        self.control_comparisons[-1] = self.control_comparisons[0]
        self.assertFalse(self.gate()["valid"])


if __name__ == "__main__":
    unittest.main()
