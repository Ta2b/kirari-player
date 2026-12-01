import unittest

from shared_desktop_preflight import assess


def desktop():
    return {
        "compute_query_ok": True,
        "sm": "8.9",
        "operator_no_video": True,
        "samples": [{"free_mib": 2048, "nvenc": 0, "nvdec": 0} for _ in range(3)],
        "contexts": [{"pid": 12, "pmon_type": "C+G", "expected_exe": "/usr/bin/compositor",
                      "observed_exe": "/usr/bin/compositor", "maps_matches": 0}],
    }


class SharedDesktopPreflight(unittest.TestCase):
    def test_known_desktop_and_numeric_idle_samples_are_eligible_only(self):
        result = assess(desktop(), True)
        self.assertTrue(result["eligible_snapshot"])
        self.assertFalse(result["authorizes_gpu"])

    def test_unreadable_or_relevant_maps_rejected(self):
        for matches in (None, 1, True):
            with self.subTest(matches=matches):
                snapshot = desktop()
                snapshot["contexts"][0]["maps_matches"] = matches
                self.assertIn("maps", " ".join(assess(snapshot, False)["reasons"]))

    def test_another_type_or_identity_does_not_pass_for_desktop(self):
        for change in ({"pmon_type": "C"}, {"observed_exe": None}, {"observed_exe": "/tmp/job"},
                       {"expected_exe": None}):
            with self.subTest(change=change):
                snapshot = desktop()
                snapshot["contexts"][0].update(change)
                self.assertFalse(assess(snapshot, False)["eligible_snapshot"])

    def test_nvenc_nvdec_activity_and_unknown_are_blocked(self):
        for engine in ("nvenc", "nvdec"):
            for value in (1, None, "N/A", False):
                with self.subTest(engine=engine, value=value):
                    snapshot = desktop()
                    snapshot["samples"][1][engine] = value
                    self.assertIn(engine, " ".join(assess(snapshot, False)["reasons"]))

    def test_full_frame_needs_higher_margin_than_small_borders(self):
        snapshot = desktop()
        snapshot["samples"][0]["free_mib"] = 1100
        self.assertTrue(assess(snapshot, False)["eligible_snapshot"])
        self.assertFalse(assess(snapshot, True)["eligible_snapshot"])
        snapshot["samples"][1]["free_mib"] = 1
        self.assertFalse(assess(snapshot, False)["eligible_snapshot"])

    def test_absence_of_telemetry_or_operator_context_fails_closed(self):
        for change in ({"compute_query_ok": False}, {"samples": []}, {"operator_no_video": None},
                       {"sm": "unknown"}, {"contexts": None}):
            with self.subTest(change=change):
                snapshot = desktop()
                snapshot.update(change)
                self.assertFalse(assess(snapshot, False)["eligible_snapshot"])


if __name__ == "__main__":
    unittest.main()
