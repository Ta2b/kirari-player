from pathlib import Path
import unittest
import numpy as np
from trt_probe import CASES, BUILD_FLAGS, contract, build_argv, diagnostic_guard, metrics
import json


class ProbeTest(unittest.TestCase):
    def test_diagnostic_recu_reel_et_incompatibilite(self):
        path = Path(__file__).resolve().parent / "logs/kirari-portable-trt.Bhl6YL.temporalfix-b2.qualification.json"
        receipt = json.loads(path.read_text())
        _, _, spec = contract("temporalfix-b2")
        self.assertEqual(diagnostic_guard(path, receipt["plan_sha256"], spec), receipt)
        with self.assertRaises(ValueError):
            diagnostic_guard(path, "wrong_plan", spec)
        with self.assertRaises(ValueError):
            diagnostic_guard(path, receipt["plan_sha256"], spec | {"input_sha256_raw_le": "different"})

    def test_contracts_exact_fp16_and_shapes(self):
        expected = {
            "temporalfix-b2": ([1, 26, 270, 480], [1, 11, 68, 120]),
            "span-c64-b4": ([1, 64, 540, 960], [1, 64, 540, 960]),
            "rife425-b4": ([1, 28, 384, 640], [1, 52, 192, 320]),
        }
        self.assertEqual(set(CASES), set(expected))
        for fixture, (input_shape, output_shape) in expected.items():
            _, _, spec = contract(fixture)
            self.assertEqual(spec["input_shape"], input_shape)
            self.assertEqual(spec["output_shape"], output_shape)
            self.assertEqual(spec["dtype"], "float16")

    def test_builder_grammar_trt11_no_weak_flags(self):
        _, _, spec = contract("temporalfix-b2")
        argv = build_argv(spec, Path("/tmp/fake.plan"), Path("/tmp/fake.json"))
        self.assertIn("--inputIOFormats=chw", argv)
        self.assertIn("--outputIOFormats=chw", argv)
        self.assertIn("--builderOptimizationLevel=3", argv)
        self.assertIn("--tilingOptimizationLevel=0", argv)
        self.assertIn("--noCompilationCache", argv)
        self.assertIn("--skipInference", argv)
        self.assertNotIn("--fp16", argv)
        self.assertFalse(any(a.startswith("--timingCacheFile") for a in BUILD_FLAGS))

    def test_fp16_metrics_no_implicit_guard(self):
        ref = np.array([0.5, 1, -1, 2], dtype="<f4")
        candidate = np.array([0.5, 1.25, -0.5, 2], dtype="<f2")
        result = metrics(candidate, ref)
        self.assertTrue(result["finite"])
        self.assertEqual(result["max_abs"], 0.5)
        self.assertEqual(result["p99_abs"], 0.5)
        self.assertNotIn("pass", result)
        self.assertFalse(metrics(np.array([np.inf, 1, -1, 2], dtype="<f2"), ref)["finite"])


if __name__ == "__main__":
    unittest.main()
