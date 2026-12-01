"""Exerce la garde sur les journaux historiques renommés, pas sur une mesure du candidat."""
from pathlib import Path
import unittest

from check_static import check

FIXTURE = Path(__file__).resolve().parents[2] / "span-rows-c64-20261129"


def rename(s):
    return s.replace("vertical16convolution_rowsI", "vertical19convolution_reverseI")


PTXAS = rename((FIXTURE / "ptxas.log").read_text())
SASS = rename((FIXTURE / "sass.txt").read_text())


class StaticGate(unittest.TestCase):
    def test_pinned_historical_format(self):
        check(PTXAS, SASS)

    def test_rejects_different_sm_and_resources(self):
        for bad in (PTXAS.replace("sm_89", "sm_80"), PTXAS.replace("168 registers", "169 registers"),
                    PTXAS.replace("0 bytes spill loads", "1 bytes spill loads")):
            with self.assertRaises(ValueError):
                check(bad, SASS)

    def test_rejects_changed_contraction(self):
        with self.assertRaisesRegex(ValueError, "comptes SASS"):
            check(PTXAS, SASS.replace("HMMA.16816.F16", "IMMA.16816.S8", 1))


if __name__ == "__main__":
    unittest.main()
