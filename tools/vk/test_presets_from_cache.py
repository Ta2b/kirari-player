#!/usr/bin/env python3
"""Tests de presets_from_cache.py sur un petit cache factice, sans GPU : python3 -I tools/vk/test_presets_from_cache.py

Le cache imite celui de l'autotuner (tune/autotune_lookup.cpp, Autotuner::save) : couches mesurées à six
colonnes, lignes sans mesure, d'une autre version des candidats ou de l'abaissement, de la porte stricte (gardées)."""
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

    def test_garde_les_trois_premiers_rangs(self):
        text, _ = self.run_script(line("span-720p", 0xA, "coopmat/64,2/1.000;direct/4,64/1.200;pix/2/1.500;wino//2.0"))
        self.assertIn('{.signature = 0x000000000000000a, .ranked = {{{"coopmat", "64,2", 1.000}, '
                      '{"direct", "4,64", 1.200}, {"pix", "2", 1.500}}}},', text)
        self.assertNotIn('"wino"', text)
        self.assertIn(f'.candidates = "{CSET}", .lowering = {LOWERING}, .entries = kNvidiaAda{CSET}', text)
        self.assertIn(f"// NvidiaAda, {CSET} : {CARD}, 1 couches.", text)
        self.assertIn(f'.driver_build = "{DRIVER}", .cards = "{CARD}"', text)

    def test_ecarte_les_lignes_sans_mesure_ou_perimees(self):
        rows = [
            line("a", 0x1, "direct/4,64/1.000", measured=False),
            line("a", 0x2, "direct/4,64/1.000", lowering=LOWERING - 1),
            line("a", 0x3, "direct/4,64/1.000", cset="c0"),
            line("a", 0x4, "direct/4,64/1.000", strict=True),
            line("a", 0x5, "coopmat/64,2/1.000"),
        ]
        text, err = self.run_script("\n".join(rows))
        self.assertIn("0x0000000000000005", text)
        self.assertIn("0x0000000000000004", text)  # porte stricte : des rangs aux sommes en float, gardés
        for absent in (1, 2, 3):
            self.assertNotIn(f"0x{absent:016x}", text)
        for why in ("sans mesure", "abaissement", "candidats"):
            self.assertIn(why, err)

    def test_fusionne_les_portees_et_signale_les_desaccords(self):
        rows = [
            line("span-720p", 0xB, "coopmat/64,2/1.000;direct/4,64/1.300"),
            line("span-1080p", 0xB, "coopmat/64,2/1.000;pix/2/1.100;direct/4,64/1.100"),
            line("rife", 0xB, "pix/2/1.000;coopmat/64,2/1.050"),
        ]
        text, err = self.run_script("\n".join(rows))
        # Par temps relatif moyen sur les trois lignes ; une variante absente d'une ligne y compte pour le
        # dernier de ses rangs : pix 1,3 en 720p, direct 1,05 pour RIFE.
        self.assertIn('.ranked = {{{"coopmat", "64,2", 1.017}, {"pix", "2", 1.133}, {"direct", "4,64", 1.150}}}', text)
        self.assertIn("choix différents", err)

    def test_le_plus_frequent_ne_passe_pas_devant_le_plus_rapide(self):
        # Le choix de deux lignes sur trois, 5 fois plus lent sur la troisième, perd contre celui qui est
        # à peine derrière lui sur les deux premières.
        rows = [
            line("rife-lite-1080p", 0x10, "coopmat/2,4/1.000;coopmat_acc16/2,4/1.020"),
            line("rife-lite-720p", 0x10, "coopmat/2,4/1.000;coopmat_acc16/2,4/1.030"),
            line("rife-1080p", 0x10, "coopmat_acc16/2,4/1.000;tiled/8,128/1.200;coopmat/2,4/5.000"),
        ]
        text, _ = self.run_script("\n".join(rows))
        self.assertIn('.ranked = {{{"coopmat_acc16", "2,4", 1.017}, {"tiled", "8,128", 1.083}, '
                      '{"coopmat", "2,4", 2.333}}}', text)

    def test_les_sommes_float_a_egalite_comme_l_autotuner(self):
        # Une ligne a gardé les sommes en float à 2,9 % de coopmat_acc16 (kPrecisionTie), l'autre a pris
        # coopmat_acc16 : 4,4 % d'écart en moyenne, les sommes en float restent en tête.
        rows = [
            line("rife-lite", 0x11, "coopmat/1,2/1.029;coopmat_acc16/1,2/1.000"),
            line("rife", 0x11, "coopmat_acc16/1,2/1.000;coopmat/1,2/1.060"),
        ]
        text, _ = self.run_script("\n".join(rows))
        self.assertIn('.ranked = {{{"coopmat", "1,2", 1.044}, {"coopmat_acc16", "1,2", 1.000}}}', text)
        # Une seule ligne : son choix reste en tête, même plus lent que la précision réduite.
        text, _ = self.run_script(line("rife-lite", 0x12, "coopmat/1,2/1.029;coopmat_acc16/1,2/1.000"))
        self.assertIn('.ranked = {{{"coopmat", "1,2", 1.029}, {"coopmat_acc16", "1,2", 1.000}}}', text)

    def test_table_m8_a_part(self):
        text, _ = self.run_script("\n".join([line("a", 0xC, "coopmat_m8/1/1.000", cset=CSET + "m8"),
                                             line("a", 0xD, "direct/4,64/1.000")]))
        self.assertIn(f'.candidates = "{CSET}m8"', text)
        self.assertIn(f'.candidates = "{CSET}"', text)

    def test_table_sans_matrices_a_part(self):
        # Un appareil sans matrices relève « q12 » (tuiles de 12 quads) : sa table ne se mêle pas aux autres.
        text, _ = self.run_script("\n".join([line("a", 0xE, "tiled/12,64,3,0,1/1.000", cset=CSET + "q12"),
                                             line("a", 0xF, "direct/4,64/1.000")]))
        self.assertIn(f'.candidates = "{CSET}q12"', text)
        self.assertIn(f'.candidates = "{CSET}"', text)


if __name__ == "__main__":
    unittest.main()
