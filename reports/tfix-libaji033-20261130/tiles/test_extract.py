"""Fixtures synthétiques uniquement ; aucune donnée synthétique dans la table Ada historique."""
import copy
import unittest

import extract as e


FORMS = "kirari-gmfss-conv 1\n1 0 32 64 1 1 0 0 0 0\n1 1 64 32 1 1 72 0 0 0\n"
NAME = "gmfss-mix-" + "c" * 64 + ".formes"
SCOPE = {"device": {"name": "NVIDIA GeForce RTX 4070 Ti", "sm": [8, 9]},
         "runtime": {"trt_integer": 110300}, "abi": {"historical_cache_id": NAME},
         "model_sha256": "a" * 64, "artifact": "fusion.fixture"}
GPU = "TensorRT 110300 sur NVIDIA GeForce RTX 4070 Ti (sm 8.9)"
SUM = "GMFSS natif, fusion : 3 convolutions réglées au banc en 1 s (4 formes mesurées, 0 écartées ; 0 sans choix ; 0 convolutions reprises d'une jumelle ; {} formes reprises du cache)"
NOTE = ("GMFSS natif, fusion, réglage : convolution 1 (3×3 64→64 sur 960×576), sommes f16 : "
        "en flux au mieux 325 µs (36 bandes par bloc, tuile 64), en tuile au mieux 299 µs : tuile gardée")
MIXED = ("GMFSS natif, fusion, réglage : convolution 1 (3×3 64→64 sur 960×576), sommes mixtes : "
         "en flux au mieux 387 µs (72 bandes par bloc, tuile 32), en tuile au mieux 447 µs : flux retenu")
COLD = "\n".join((GPU, SUM.format(0), NOTE, MIXED,
                  "GMFSS natif retenu pour la fusion (fixture)", SCOPE["artifact"]))
WARM = "\n".join((GPU, SUM.format(2),
                  "GMFSS natif retenu pour la fusion : mélange repris du verdict", SCOPE["artifact"]))
RESULT_COLD = {"reused": [0, 0], "forms": [NAME]}
RESULT_WARM = {"reused": [0, 2], "forms": [NAME]}


def samples():
    return {"schema": e.TRACE, "samples": [
        {"key": {
            "device": {"platform": "linux", "name": "NVIDIA GeForce RTX 4070 Ti", "sm": [8, 9],
                       "sms": 60, "uuid": "a" * 32},
            "runtime": {"driver": "fixture", "cuda": "fixture", "trt": "fixture", "compiler": "fixture"},
            "abi": {"layout_schema": "fixture-conv-v1", "source_build_sha256": "b" * 64},
            "model_sha256": "c" * 64, "route": "fixture-layer-only", "layer": 1, "sums": "f16",
            "shape": {"kind": "3x3", "cin": 64, "cout": 64, "ih": 8, "iw": 16, "oh": 8, "ow": 16,
                      "batch": 1, "phases": 1, "in_ld": 64, "out_ld": 64, "layout": "nhwc",
                      "epilogue": "relu", "stride": [1, 1], "padding": [1, 1],
                      "input_dtype": "fp16", "output_dtype": "fp16", "weight_dtype": "fp16"}},
         "config": e.config([32, 64, 1, 1, 0, 0, 0, 0]),
         "measurement": {"method": "cuda_graph_elapsed_us", "band_rows": 8, "tested": 4,
                         "local_parity": True, "selected_us": 3.1, "reference_us": 3.4},
         "evidence_sha256": "d" * 64}]}


class TileTests(unittest.TestCase):
    def test_strict_cache_parser(self):
        forms = e.gmfss_forms(FORMS)
        self.assertEqual(forms[(1, 1)]["bands"], 72)
        for bad in (FORMS + FORMS.splitlines()[1] + "\n", FORMS.replace("32 64", "17 64"),
                    FORMS.strip(), FORMS.replace("1 0", "1 3", 1)):
            with self.assertRaises(ValueError):
                e.gmfss_forms(bad)

    def test_old_verdict_only_records_config(self):
        text = ("kirari-rife-natif-verdict 3\noptions 0 1\nfused_end 0\ntrt_db 45.0\napart -\n"
                "staged 0\ntuned 1\n1 2 0 32 64 1 1 0 0 0 0\n")
        row, = e.rife_verdict(text).values()
        self.assertEqual(row["ct"], 64)
        self.assertNotIn("oh", row)
        self.assertNotIn("latency", row)
        with self.assertRaises(ValueError):
            e.rife_verdict(text + text.splitlines()[-1] + "\n")

    def test_legacy_join_and_rounding_scope(self):
        rows, coverage = e.legacy_entries(e.gmfss_forms(FORMS), COLD, WARM,
                                          RESULT_COLD, RESULT_WARM, SCOPE, NAME)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["measurement"]["selected_us"], 299)
        self.assertEqual(rows[1]["measurement"]["selected_us"], 387)
        self.assertEqual(rows[0]["status"], "historical_context_only")
        self.assertIsNone(rows[0]["key"]["shape"]["layout"])
        self.assertIsNone(rows[0]["measurement"]["band_rows"])
        self.assertEqual(coverage["rows_without_usable_comparison"], 0)

    def test_ambiguous_and_mismatched_notes_excluded(self):
        rows, coverage = e.legacy_entries(e.gmfss_forms(FORMS), COLD + "\n" + NOTE, WARM,
                                          RESULT_COLD, RESULT_WARM, SCOPE, NAME)
        self.assertEqual(len(rows), 1)
        self.assertEqual(coverage["ambiguous_or_inconsistent"], 1)
        rows, coverage = e.legacy_entries(e.gmfss_forms(FORMS), COLD.replace("72 bandes", "36 bandes"), WARM,
                                          RESULT_COLD, RESULT_WARM, SCOPE, NAME)
        self.assertEqual(len(rows), 1)
        self.assertEqual(coverage["ambiguous_or_inconsistent"], 1)

    def test_no_revalidation_no_legacy_entry(self):
        with self.assertRaises(ValueError):
            e.legacy_entries(e.gmfss_forms(FORMS), COLD, WARM.replace("2 formes reprises", "1 formes reprises"),
                             RESULT_COLD, RESULT_WARM, SCOPE, NAME)
        with self.assertRaises(ValueError):
            e.legacy_entries(e.gmfss_forms(FORMS), COLD, WARM.replace("sm 8.9", "sm 8.0"),
                             RESULT_COLD, RESULT_WARM, SCOPE, NAME)

    def test_structured_exact_key_only(self):
        data = samples()
        one = copy.deepcopy(data["samples"][0])
        one["key"]["shape"]["ow"] = 32
        two = copy.deepcopy(data["samples"][0])
        two["key"]["abi"]["source_build_sha256"] = "e" * 64
        three = copy.deepcopy(data["samples"][0])
        three["key"]["device"]["uuid"] = "f" * 32
        data["samples"] += [one, two, three]
        entries = e.export_structured(data)["entries"]
        self.assertEqual(len(entries), 4)
        self.assertTrue(all(row["status"] == "requires_local_revalidation" for row in entries))

    def test_competing_winners_do_not_pick_an_arbitrary_one(self):
        data = samples()
        alternate = copy.deepcopy(data["samples"][0])
        alternate["config"]["ct"] = 32
        data["samples"].append(alternate)
        result = e.export_structured(data)
        self.assertEqual(result["entries"], [])
        self.assertEqual(len(result["conflicts"]), 1)
        self.assertIsNone(e.lookup(result, data["samples"][0]["key"]))

    def test_lookup_never_returns_a_historical_or_inexact_key(self):
        data = samples()
        key = data["samples"][0]["key"]
        table = e.export_structured(data)
        self.assertEqual(e.lookup(table, key), data["samples"][0]["config"])
        for field, subfield, changed in (("abi", "source_build_sha256", "e"*64),
                                         ("shape", "layout", "nchw"), ("device", "uuid", "f"*32)):
            other = copy.deepcopy(key)
            other[field][subfield] = changed
            self.assertIsNone(e.lookup(table, other))
        table["entries"][0]["status"] = "historical_context_only"
        self.assertIsNone(e.lookup(table, key))
        table["schema"] = "future-v2"
        self.assertIsNone(e.lookup(table, key))

    def test_missing_shape_parity_or_invalid_timing_refused(self):
        for changes in ({"local_parity": False}, {"selected_us": float("inf")}, {"reference_us": float("nan")},
                        {"tested": 1}, {"band_rows": 9}, {"selected_us": 4.0}):
            data = samples()
            data["samples"][0]["measurement"].update(changes)
            with self.assertRaises(ValueError):
                e.export_structured(data)
        data = samples()
        data["samples"][0]["key"]["shape"]["layout"] = None
        with self.assertRaises(ValueError):
            e.export_structured(data)


if __name__ == "__main__":
    unittest.main()
