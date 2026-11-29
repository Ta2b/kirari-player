"""Contrôles CPU du découpage F(2,3) vertical des résidus D1."""

import os
import unittest

import numpy as np

from residual_vertical_oracle import direct, epilogue, transform_weights, vertical
from bench_residual_vertical import decide, metrics


class VerticalTests(unittest.TestCase):
    def test_convolution_signes_et_bords_impairs(self):
        rng = np.random.default_rng(425)
        # Valeurs dyadiques petites : les sommes/transformées sont exactes en FP16.
        weight = (rng.integers(-2, 3, (32, 32, 3, 3)) / 64).astype(np.float16)
        for h, w in ((1, 1), (2, 3), (5, 7), (3, 33)):
            with self.subTest(h=h, w=w):
                x = (rng.integers(-4, 5, (h, w, 32)) / 32).astype(np.float16)
                u = transform_weights(weight)
                self.assertEqual(u.shape, (3, 4, 32, 32))
                self.assertEqual(u.dtype, np.float16)
                np.testing.assert_array_equal(vertical(x, u), direct(x, weight))

    def test_epilogue_arrondit_avant_skip(self):
        x = np.array([[[np.float16(0.125), np.float16(-0.125)]]])
        conv = np.array([[[0.12497, -0.12497]]], dtype=np.float32)
        bias = np.array([0.125, -0.125], dtype=np.float32)
        slope = np.array([0.2, 0.3], dtype=np.float32)
        rounded = (conv + bias).astype(np.float16).astype(np.float32)
        added = rounded + x.astype(np.float32)
        expected = np.where(added < 0, added * slope, added).astype(np.float16)
        np.testing.assert_array_equal(epilogue(x, conv, bias, slope), expected)

    def test_porte_rejette_non_fini_et_un_seul_pixel(self):
        reference = np.zeros((2, 2, 32), dtype=np.float16)
        value = reference.copy()
        self.assertTrue(metrics(value, reference)["admis"])
        value[-1, -1, -1] = .01
        self.assertFalse(metrics(value, reference)["admis"])
        value[-1, -1, -1] = np.nan
        self.assertEqual(metrics(value, reference), {"non_finite": 1, "admis": False})

    def test_decision_exige_les_deux_abba_et_les_queues(self):
        runs = []
        for cycle in range(2):
            for mode in ("cuda", "vertical", "vertical", "cuda"):
                t = 280. if mode == "cuda" else 230.
                runs.append({"concurrent": "vertical", "cycle": cycle, "variante": mode,
                             "p50_us": t, "p95_us": t + 20., "p99_us": t + 30.})
        self.assertTrue(decide(runs, "vertical")["admis"])
        runs[5]["p99_us"] = 1000.
        self.assertFalse(decide(runs, "vertical")["admis"])

    @unittest.skipUnless(os.environ.get("TRITON_INTERPRET") == "1", "Interpréteur CPU Triton optionnel")
    def test_kernel_interprete_bord_impair(self):
        import torch
        from residual_vertical import residual_vertical

        rng = np.random.default_rng(2)
        x = (rng.integers(-4, 5, (5, 7, 32)) / 32).astype(np.float16)
        weights = (rng.integers(-2, 3, (32, 32, 3, 3)) / 64).astype(np.float16)
        bias = np.linspace(-.1, .1, 32, dtype=np.float32)
        slope = np.full(32, .2, dtype=np.float32)
        expected = epilogue(x, direct(x, weights), bias, slope)
        u = np.ascontiguousarray(transform_weights(weights).transpose(1, 0, 2, 3))
        src, filt, b, s = map(torch.from_numpy, (x, u, bias, slope))
        for packed in (False, True):
            dst = torch.full_like(src, float("nan"))
            residual_vertical[(1, 3)](src, filt, b, s, dst, 5, 7, 32, packed, num_warps=4)
            np.testing.assert_array_equal(dst.numpy(), expected)


if __name__ == "__main__":
    unittest.main()
