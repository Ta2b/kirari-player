"""Contrats CPU du banc de registre, pas de lecteur ni GPU."""
import tempfile
from pathlib import Path
import unittest

from nvidia_rife_capsules_abba import graph_counts, measurement_order, partition_counts, plan_map, route_signature


class RifeCapsulesAbbaTests(unittest.TestCase):
    def test_plan_exact_and_duplicates(self):
        key = "aji-v3-" + "a" * 64 + ".engine"
        line = f"[prepare] role 1920x1088 : moteur en cache {key}"
        self.assertEqual(plan_map(line + "\n" + line), {"role": key})
        with self.assertRaises(ValueError):
            plan_map(line + "\n" + line.replace("a" * 64, "b" * 64))

    def test_trt_and_hybrid_route_are_not_interchangeable(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            self.assertEqual(route_signature("", "trt", cache, False)["options"], [0] * 5)
            verdict = cache / "rife-natif-1234567890abcdef.verdict"
            verdict.write_text("kirari-rife-natif-verdict 2\noptions 0 0 0 2 1\nfused_end 1\ntrt_db 46.7\napart -\n")
            route = "encodeur TensorRT, bloc 0 TensorRT, bloc 1 TensorRT, bloc 2 f16 et tête f32, bloc 3 f16"
            hybrid = "RIFE Lite : encodeur hybride retenu, 10 codes identiques, 0.5 → 0.2 ms"
            fresh = f"RIFE natif retenu (1920×1088, {route} ; chaîne contre la référence ...)\n{hybrid}"
            cached = f"RIFE natif repris du verdict gardé (1920×1088, {route}, fin fondue ; chaîne ...)\n{hybrid}"
            self.assertEqual(route_signature(fresh, "hybrid", cache, True)["options"], (0, 0, 0, 2, 1))
            self.assertEqual(route_signature(cached, "hybrid", cache, False)["fused_end"], "1")
            with self.assertRaises(ValueError):
                route_signature(fresh, "hybrid", cache, False)
            with self.assertRaises(ValueError):
                route_signature(cached.replace("bloc 2 f16 et tête f32", "bloc 2 TensorRT"), "hybrid", cache, False)
            with self.assertRaises(ValueError):
                route_signature(cached, "trt", cache, False)

    def test_counters_old_and_new(self):
        old = "RIFE fusionné : graphes CUDA, 100 rejeux, 5 captures, 0 refusées, 0 rejeux refusés, 2 lancements directs faute de place"
        new = old.replace("lancements directs", "directs") + ", 40 préparations refusées, 0 directs imposés"
        self.assertEqual(graph_counts(old)[0], (100, 5, 0, 0, 2, 0, 0))
        self.assertEqual(graph_counts(new)[0], (100, 5, 0, 0, 2, 40, 0))
        with self.assertRaises(ValueError):
            graph_counts(new.replace("0 rejeux refusés", "1 rejeux refusés"))

    def test_hybrid_qualification_not_measured(self):
        order = measurement_order("hybrid", 1)
        self.assertEqual(order[:4], [(False, "qualify"), (True, "qualify"), (False, "warm"), (True, "warm")])
        self.assertEqual(order[4:], [(False, "measure"), (True, "measure"), (True, "measure"), (False, "measure")])

    def test_partition_requires_real_mode_and_counters(self):
        line = ("RIFE fusionné 1920×1088 : 4 clés de chaîne en dernière génération, 19 encodages doubles, "
                "405 suivants, 300 gardés ; encodeur ordinaire 401 rejeux, 6 captures, 0 préparations refusées, "
                "0 hors registre, 6 contextes résidents (partition : true)")
        marker = "RIFE fusionné : graphes partitionnés, encodeur ordinaire et fin directe\n"
        self.assertEqual(partition_counts(marker + line, True)[0]["keys"], 4)
        self.assertEqual(partition_counts(line.replace("true", "false"), False)[0]["partitioned"], False)
        with self.assertRaises(ValueError):
            partition_counts(line, True)
        with self.assertRaises(ValueError):
            partition_counts(marker + line, False)
        with self.assertRaises(ValueError):
            partition_counts(marker, True)


if __name__ == "__main__":
    unittest.main()
