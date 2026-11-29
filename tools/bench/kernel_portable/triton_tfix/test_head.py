"""Contrôle CPU des découpages et des halos de la tête de confiance."""

import os
import unittest

import numpy as np

from head_oracle import CENTER, SUPPORT, packing, pad_input, check_shared


class HeadTests(unittest.TestCase):
    def test_partition_et_rangement_des_poids(self):
        w = np.arange(32 * 25 * 9, dtype=np.float32).reshape(32, 25, 3, 3)
        self.assertEqual(sorted(CENTER + SUPPORT), list(range(25)))
        for channels, size in ((CENTER, 64), (SUPPORT, 192), (tuple(range(25)), 256)):
            p = packing(w, channels, size)
            expected = w[:, channels].transpose(2, 3, 1, 0).reshape(-1, 32).astype(np.float16)
            np.testing.assert_array_equal(p[:len(expected)], expected)
            np.testing.assert_array_equal(p[len(expected):], 0)

    def test_invariant_et_padding(self):
        x = np.zeros((6, 25, 3, 5), np.float16)
        x[:, SUPPORT] = np.arange(6, dtype=np.float16)[:, None, None, None]
        self.assertTrue(check_shared(x))
        y = pad_input(x)
        np.testing.assert_array_equal(y[..., :25], x.transpose(0, 2, 3, 1))
        np.testing.assert_array_equal(y[..., 25:], 0)
        x[5, CENTER[-1], 2, 4] = np.float16(1)
        self.assertFalse(check_shared(x))

    def test_porte_atomique_et_abba(self):
        from bench_head import decide, metric
        y = np.zeros((6, 1, 5, 9), np.float32)
        self.assertTrue(metric(y, y)["admis"])
        candidate = y.copy()
        candidate[5, 0, -1, -1] = .01
        self.assertFalse(metric(candidate, y)["admis"])
        candidate[5, 0, -1, -1] = np.nan
        self.assertFalse(metric(candidate, y)["admis"])
        rows = []
        for cycle in range(2):
            for mode in ("cuda", "triton", "triton", "cuda"):
                t = 200 if mode == "cuda" else 180
                rows.append(dict(baseline="cuda", candidate="triton", cycle=cycle, mode=mode,
                                 p50=t, p95=t+5, p99=t+10))
        self.assertTrue(decide(rows, "cuda", "triton")["admis"])
        rows[-2]["p99"] = 1000
        self.assertFalse(decide(rows, "cuda", "triton")["admis"])

    @unittest.skipUnless(os.environ.get("TRITON_INTERPRET") == "1", "Interpréteur CPU optionnel")
    def test_fusion_halos_bords_et_appuis(self):
        import torch
        from head import fused_head
        from head_oracle import cpu_staged, prepare
        rng = np.random.default_rng(22)
        x = (rng.integers(-8, 9, (6, 25, 5, 9)) / 32).astype(np.float16)
        x[:, CENTER] = x[0, CENTER]
        weights = [(rng.integers(-4, 5, (n, c, 3, 3)) / 64).astype(np.float16)
                   for n, c in ((32, 25), (32, 32), (1, 32))]
        biases = [(rng.integers(-4, 5, n) / 32).astype(np.float32) for n in (32, 32, 1)]
        expected = cpu_staged(x, weights, biases, .2)
        source = torch.from_numpy(pad_input(x))
        full, shared, other, w2, w3, b1, b2, b3 = map(torch.from_numpy, prepare(weights, biases))
        for share in (False, True):
            actual = torch.full((6, 5, 9, 8), float("nan"), dtype=torch.float16)
            grid = (2, 2, 1 if share else 6)
            fused_head[grid](source, full, shared, other, w2, w3, b1, b2, b3, actual,
                             5, 9, 8, 4, 128, 64, 32, share, .2, num_warps=4)
            np.testing.assert_allclose(actual.numpy()[..., 0], expected[:, 0], rtol=0, atol=.00049)
            np.testing.assert_array_equal(actual.numpy()[..., 1:], 0)


if __name__ == "__main__":
    unittest.main()
