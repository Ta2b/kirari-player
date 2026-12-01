"""Contrats CPU du vérificateur HDR ; pas de GPU ni de lecteur lancé."""
import unittest

from lumieres_gpu import extinction_gate


class ExtinctionGateTest(unittest.TestCase):
    def setUp(self):
        self.amplitudes = [0] * 40
        self.amplitudes[27] = 55
        self.index = {i * 42_000: i for i in range(len(self.amplitudes))}
        self.captures = {
            "guided": [{"pts_us": i * 42_000, "sure_percent_rounded": 4 if i == 27 else 0}
                       for i in (24, 27, 29, 30, 31, 32, 33)],
            "control": [{"pts_us": 27 * 42_000, "sure_percent_rounded": 0}],
        }
        self.comparisons = [{"source_index": i, "amplitude": self.amplitudes[i],
                             "halo_roi": {"p95": 5.0 if i == 27 else 0.0,
                                          "share_over_1": 0.2 if i == 27 else 0.0}}
                            for i in (27, 29, 30, 31, 32, 33)]

    def gate(self, require_render=True):
        return extinction_gate(self.captures, self.comparisons, self.index,
                               self.amplitudes, require_render)

    def test_positive_and_extinct(self):
        self.assertTrue(self.gate()["valid"])

    def test_stale_mask_even_when_pixels_unchanged(self):
        self.captures["guided"][2]["sure_percent_rounded"] = 6
        result = self.gate()
        self.assertFalse(result["valid"])
        self.assertEqual(result["masked_quiet_frames"][0]["index"], 29)

    def test_disabled_guidance_is_not_a_fix(self):
        self.captures["guided"][1]["sure_percent_rounded"] = 0
        self.assertFalse(self.gate()["valid"])

    def test_missing_control_is_not_neutral(self):
        self.captures["control"][0]["sure_percent_rounded"] = None
        self.assertFalse(self.gate()["valid"])

    def test_bright_fixture_must_change_pixels_while_pulse(self):
        self.comparisons[0]["halo_roi"]["share_over_1"] = 0.0
        self.assertFalse(self.gate(require_render=True)["valid"])
        self.assertTrue(self.gate(require_render=False)["valid"])

    def test_visible_residual_is_not_neutral(self):
        self.comparisons[1]["halo_roi"]["p95"] = 0.3
        self.assertFalse(self.gate()["valid"])

    def test_too_few_pts_is_not_evidence(self):
        self.captures["guided"].pop()
        self.assertFalse(self.gate()["valid"])

    def test_too_few_paired_pts_is_not_evidence(self):
        self.comparisons.pop()
        self.assertFalse(self.gate()["valid"])


if __name__ == "__main__":
    unittest.main()
