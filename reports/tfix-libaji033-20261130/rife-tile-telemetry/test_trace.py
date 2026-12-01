import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from read_trace import decode


class TraceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory(prefix="kirari-rife-trace-") as directory:
            executable = Path(directory) / "probe"
            source = Path(__file__).with_name("test_trace.cpp")
            subprocess.run(
                [os.environ.get("CXX", "c++"), "-std=c++20", "-Wall", "-Wextra", "-Werror",
                 str(source), "-o", str(executable)], check=True,
            )
            cls.raw = subprocess.run([executable], capture_output=True, check=True).stderr

    def test_identity_escaped_and_disabled_scope_is_silent(self):
        runs = decode(b"journal normal\n" + self.raw)["runs"]
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertEqual(run["verdict_identity"], "carte\t|clé\n")
        self.assertEqual((run["sm_count"], run["model_width"], run["model_height"]), (60, 1920, 1088))
        self.assertEqual(run["piece_sha256"], ["a" * 64])
        self.assertEqual(run["status"], "trial_error")

    def test_resident_keeps_its_own_score_and_refusal_does_not_win(self):
        layer = decode(self.raw)["runs"][0]["layers"][0]
        self.assertEqual((layer["shape"]["ow"], layer["shape"]["cin_padded"]), (24, 32))
        self.assertEqual([c["score_ms"] for c in layer["candidates"]], [.5, .0625, None, .25])
        self.assertEqual([c["status"] for c in layer["candidates"]],
                         ["eligible", "parity_refused", "unavailable", "eligible"])
        self.assertEqual(layer["winner"], 3)
        self.assertEqual(layer["candidates"][3]["config"]["resident_residual"], 1)

    def test_timing_error_has_no_score_or_winner(self):
        layer = decode(self.raw)["runs"][0]["layers"][1]
        self.assertEqual(layer["status"], "aborted")
        self.assertIsNone(layer["winner"])
        self.assertEqual(layer["candidates"][0]["status"], "timing_error")
        self.assertIsNone(layer["candidates"][0]["score_ms"])

    def test_missing_end_and_winner_not_measured_rejected(self):
        with self.assertRaises(ValueError):
            decode(self.raw.rsplit(b"KR425\tend\t", 1)[0])
        with self.assertRaises(ValueError):
            decode(self.raw.replace(b"KR425\tpick\t32,32,1,1,0,0,0,1",
                                    b"KR425\tpick\t16,32,1,1,0,0,0,1"))


if __name__ == "__main__":
    unittest.main()
