"""Régressions du banc sur les retours du compositeur et un lecteur bloqué dans le pilote."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

from lecture import presentation, run


class Lecture(unittest.TestCase):
    def test_retour_du_compositeur(self):
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "lecture"
            stem.with_suffix(".tsv").write_text(
                "fresh\tpresent_id\tfeedback_id\tvisible_us\thost_us\tpts_us\tdisplay_gpu_us\tlevel\n"
                "1\t1\t0\t0\t1000\t0\t2\ttiming\n"
                "1\t2\t0\t0\t2000\t1000\t2\ttiming\n"
                "0\t3\t0\t0\t2500\t1000\t2\ttiming\n"
                "1\t4\t0\t0\t3000\t2000\t2\ttiming\n")
            sidecar = stem.with_suffix(".screen.tsv")
            header = "seq\tpresented_us\trefresh_ns\tmsc\tflags\n"
            sidecar.write_text(header + "1\t1000\t1000000\t0\t0\n")
            first = presentation(stem)
            self.assertEqual(first["feedback"], 1)
            self.assertIsNone(first["visible_fps"])
            sidecar.write_text(header + "4\t3000\t1000000\t0\t0\n1\t1000\t1000000\t0\t0\n"
                               "3\t2000\t1000000\t0\t0\n2\t2000\t1000000\t0\t0\n")
            shown = presentation(stem)
            self.assertEqual((shown["feedback"], shown["fresh"]), (2, 3))
            self.assertEqual((shown["visible_fps"], shown["fresh_fps"]), (500, 1000))

    def test_garde_de_presentation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache / "kirari").mkdir()
            marker = cache / "kirari/present-stall.txt"
            marker.write_text("ancien pilote")
            args = [sys.executable, "-c", "pass", "play"]
            env = dict(os.environ, XDG_CACHE_HOME=tmp)
            run(args, cache / "normal.log", 10, env)
            args[2] = "from pathlib import Path; import sys,time; Path(sys.argv[2]).write_text('blocage'); time.sleep(20)"
            with self.assertRaisesRegex(RuntimeError, "blocage de présentation"):
                run([*args, str(marker)], cache / "figé.log", 5, env)


if __name__ == "__main__":
    unittest.main()
