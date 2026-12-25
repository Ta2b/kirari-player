#!/usr/bin/env python3
"""Tests of presets_from_cache.py on a small fake cache, without a GPU: python3 -I tools/vk/test_presets_from_cache.py

The cache imitates the autotuner's (tune/autotune_lookup.cpp, Autotuner::save): measured layers with six columns,
lines without measurement, of another candidates or lowering version, of the strict gate (kept)."""
import importlib.util
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SCRIPT = HERE / "presets_from_cache.py"


def load():
    spec = importlib.util.spec_from_file_location("presets_from_cache", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["presets_from_cache"] = module
    spec.loader.exec_module(module)
    return module


presets = load()
CSET = presets.candidate_set()
LOWERING = presets.lowering_version()
CARD = "10de:2782:NVIDIA"
DRIVER = "615.78.08:9a13a200"


def line(scope, signature, ranking, cset=CSET, lowering=LOWERING, strict=False, measured=True):
    key = f"{CARD}|{scope}|{signature:016x}|{cset}" + ("|strict" if strict else "")
    variant, tuning, _ = ranking.split(";")[0].split("/")
    cells = [key, variant, tuning, DRIVER]
    if measured:
        cells += [str(lowering), ranking]
    return "\t".join(cells)


class PresetsFromCache(unittest.TestCase):
    def run_script(self, cache_text, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            cache = pathlib.Path(tmp, "autotune.tsv")
            cache.write_text(cache_text + "\n", encoding="utf-8")
            out = pathlib.Path(tmp, "presets.cpp")
            run = subprocess.run([sys.executable, "-I", str(SCRIPT), "--family", "NvidiaAda", str(cache),
                                  "--out", str(out), *extra], capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            return out.read_text(encoding="utf-8"), run.stderr

    def test_keeps_the_first_three_ranks(self):
        text, _ = self.run_script(line("span-720p", 0xA, "coopmat/64,2/1.000;direct/4,64/1.200;pix/2/1.500;wino//2.0"))
        self.assertIn('{.signature = 0x000000000000000a, .ranked = {{{"coopmat", "64,2", 1.000}, '
                      '{"direct", "4,64", 1.200}, {"pix", "2", 1.500}}}},', text)
        self.assertNotIn('"wino"', text)
        self.assertIn(f'.candidates = "{CSET}", .lowering = {LOWERING}, .entries = kNvidiaAda{CSET}', text)
        self.assertIn(f"// NvidiaAda, {CSET}: {CARD}, 1 layers.", text)
        self.assertIn(f'.driver_build = "{DRIVER}", .cards = "{CARD}"', text)

    def test_drops_rows_without_measure_or_stale(self):
        rows = [
            line("a", 0x1, "direct/4,64/1.000", measured=False),
            line("a", 0x2, "direct/4,64/1.000", lowering=LOWERING - 1),
            line("a", 0x3, "direct/4,64/1.000", cset="c0"),
            line("a", 0x4, "direct/4,64/1.000", strict=True),
            line("a", 0x5, "coopmat/64,2/1.000"),
        ]
        text, err = self.run_script("\n".join(rows))
        self.assertIn("0x0000000000000005", text)
        self.assertIn("0x0000000000000004", text)  # strict gate: ranks with float sums, kept
        for absent in (1, 2, 3):
            self.assertNotIn(f"0x{absent:016x}", text)
        for why in ("without measurement", "lowering", "candidate"):
            self.assertIn(why, err)

    def test_a_reshaped_layer_keeps_its_ranks(self):
        collected, played = next(iter(presets.RESHAPED.items()))
        text, _ = self.run_script(line("drba", collected, "direct/2,64/1.000"))
        self.assertIn(f'{{.signature = 0x{played:016x}, .ranked = {{{{{{"direct", "2,64", 1.000}}}}}}}},', text)
        self.assertNotIn(f"0x{collected:016x}", text)

    def test_merges_the_scopes_and_reports_disagreements(self):
        rows = [
            line("span-720p", 0xB, "coopmat/64,2/1.000;direct/4,64/1.300"),
            line("span-1080p", 0xB, "coopmat/64,2/1.000;pix/2/1.100;direct/4,64/1.100"),
            line("rife", 0xB, "pix/2/1.000;coopmat/64,2/1.050"),
        ]
        text, err = self.run_script("\n".join(rows))
        # By mean relative time over the three lines; a variant missing from a line counts there as the last
        # of its ranks: pix 1.3 at 720p, direct 1.05 for RIFE.
        self.assertIn('.ranked = {{{"coopmat", "64,2", 1.017}, {"pix", "2", 1.133}, {"direct", "4,64", 1.150}}}', text)
        self.assertIn("different choices", err)

    def test_most_frequent_does_not_beat_the_fastest(self):
        # The choice of two lines out of three, 5 times slower on the third, loses against the one barely
        # behind it on the first two.
        rows = [
            line("rife-lite-1080p", 0x10, "coopmat/2,4/1.000;coopmat_acc16/2,4/1.020"),
            line("rife-lite-720p", 0x10, "coopmat/2,4/1.000;coopmat_acc16/2,4/1.030"),
            line("rife-1080p", 0x10, "coopmat_acc16/2,4/1.000;tiled/8,128/1.200;coopmat/2,4/5.000"),
        ]
        text, _ = self.run_script("\n".join(rows))
        self.assertIn('.ranked = {{{"coopmat_acc16", "2,4", 1.017}, {"tiled", "8,128", 1.083}, '
                      '{"coopmat", "2,4", 2.333}}}', text)

    def test_float_sums_tie_like_the_autotuner(self):
        # One line kept float sums at 2.9 % of coopmat_acc16 (kPrecisionTie), the other took coopmat_acc16: a
        # 4.4 % difference on average, float sums stay ahead.
        rows = [
            line("rife-lite", 0x11, "coopmat/1,2/1.029;coopmat_acc16/1,2/1.000"),
            line("rife", 0x11, "coopmat_acc16/1,2/1.000;coopmat/1,2/1.060"),
        ]
        text, _ = self.run_script("\n".join(rows))
        self.assertIn('.ranked = {{{"coopmat", "1,2", 1.044}, {"coopmat_acc16", "1,2", 1.000}}}', text)
        # A single line: its choice stays ahead, even if slower than reduced precision.
        text, _ = self.run_script(line("rife-lite", 0x12, "coopmat/1,2/1.029;coopmat_acc16/1,2/1.000"))
        self.assertIn('.ranked = {{{"coopmat", "1,2", 1.029}, {"coopmat_acc16", "1,2", 1.000}}}', text)

    def test_table_m8_a_part(self):
        text, _ = self.run_script("\n".join([line("a", 0xC, "coopmat_m8/1/1.000", cset=CSET + "m8"),
                                             line("a", 0xD, "direct/4,64/1.000")]))
        self.assertIn(f'.candidates = "{CSET}m8"', text)
        self.assertIn(f'.candidates = "{CSET}"', text)

    def test_table_sans_matrices_a_part(self):
        # A device without matrices records "q12" (tiles of 12 quads): its table does not mix with the others.
        text, _ = self.run_script("\n".join([line("a", 0xE, "tiled/12,64,3,0,1/1.000", cset=CSET + "q12"),
                                             line("a", 0xF, "direct/4,64/1.000")]))
        self.assertIn(f'.candidates = "{CSET}q12"', text)
        self.assertIn(f'.candidates = "{CSET}"', text)


if __name__ == "__main__":
    unittest.main()
