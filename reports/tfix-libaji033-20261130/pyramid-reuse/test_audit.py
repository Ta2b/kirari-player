import unittest
from pathlib import Path

from audit import (
    BACKEND, CANDIDATE, SOURCE, Divergence, audit, counterexample, inventory,
)


class PyramidAuditTest(unittest.TestCase):
    def test_real_stock_and_candidate_have_same_packed_l2_readers(self):
        for variant, overlay in (("stock", None), ("separe", CANDIDATE)):
            with self.subTest(variant=variant):
                result = audit(SOURCE, overlay)
                self.assertEqual(result["pyramide"], {
                    "producteur": "encodeur par image fraîche",
                    "lecteurs": {"X0": 8, "glue": [4, 2], "confiance": 2},
                    "appel_essai": "qualification native seulement",
                })
                self.assertEqual(result["variante"], variant)
                self.assertEqual(result["reemploi"], "déjà partagé")

    def test_unexpected_producer_in_backend_requires_reaudit(self):
        path = SOURCE / BACKEND / "tfix_blend_kernels.cu"
        changed = path.read_text() + "\nvoid extra() { launch_tfix_pyramid(rgb, p, h, w, false, s); }"
        with self.assertRaisesRegex(Divergence, "inventaire launch_tfix_pyramid"):
            audit(SOURCE, overrides={path: changed})

    def test_replacing_warped_rgb_with_unwarped_rgb_requires_reaudit(self):
        for candidate in (None, CANDIDATE):
            with self.subTest(candidate=candidate):
                path = candidate or SOURCE / BACKEND / "tfix_blend_kernels.cu"
                changed = path.read_text().replace(
                    "warp::rounded(tfix::zero_sample(image + c * plane, tap))", "0.0F", 1,
                )
                with self.assertRaisesRegex(Divergence, "RGB déplacé"):
                    audit(SOURCE, candidate, overrides={path: changed})

    def test_packed_pointer_is_not_an_epoch_key(self):
        path = SOURCE / "app/play/temporal_window.cpp"
        changed = path.read_text().replace("r.epoch == frame.epoch && ", "", 1)
        with self.assertRaisesRegex(Divergence, "clé par image"):
            audit(SOURCE, overrides={path: changed})

    def test_candidate_must_keep_the_second_pass_in_fp32(self):
        path = CANDIDATE.with_name("tfix_conf_filter_tile.cuh")
        changed = path.read_text().replace("= sum;", "= __float2half_rn(sum);", 1)
        with self.assertRaisesRegex(Divergence, "intermédiaire FP32"):
            audit(SOURCE, CANDIDATE, overrides={path: changed})

    def test_inventory_ignores_comments_and_string_literals(self):
        calls = inventory({Path("a.cu"): '''// launch_tfix_pyramid(ignored)
"tfix::pyramid(ignored)";
/* pyramid_kernel<<<ignored>>>(); */
tfix::pyramid (s, r, 2);
'''})
        self.assertEqual(calls["tfix::pyramid"], {"a.cu": [4]})
        self.assertFalse(calls["launch_tfix_pyramid"])
        self.assertFalse(calls["pyramid_kernel<<<"])

    def test_post_warp_downsample_is_not_warp_of_cached_level(self):
        self.assertEqual(counterexample(), {
            "L2_brut_sur_1024": 100,
            "L2_apres_warp_sur_1024": 50,
            "warp_de_L2_sur_1024": 55,
        })


if __name__ == "__main__":
    unittest.main()
