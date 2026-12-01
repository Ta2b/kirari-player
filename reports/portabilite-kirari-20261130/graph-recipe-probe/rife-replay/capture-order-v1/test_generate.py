from copy import deepcopy
import unittest

from generate import CAPTURES, INVENTORY, classify, derive, load, stages


class CaptureOrderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipe = load(INVENTORY)
        cls.captures = classify(CAPTURES / "captures.ndjson", load(CAPTURES / "receipt.json"))

    def test_derives_all_capture_modes_and_marks_opaque_ranges(self):
        orders, evidence = derive(self.captures, self.recipe)
        self.assertEqual(list(orders["Both"][:3]), ["cast", "E(A)", "E(B)"])
        self.assertEqual(list(orders["Second"][:3]), ["cast", "shift(B→A)", "E(B)"])
        self.assertEqual(orders["None"][0], "entry")
        self.assertTrue(evidence[0]["stages"][0]["opaque_cuda_plan"])
        self.assertFalse(evidence[2]["stages"][0]["opaque_cuda_plan"])
        self.assertEqual(evidence[2]["stages"][-1]["portable_stages"], ("glue4", "B4", "finish"))

    def test_unmapped_range_is_rejected(self):
        capture = deepcopy(self.captures[2])
        capture["ranges"][0]["stage"] = "nouveau_moteur"
        with self.assertRaisesRegex(ValueError, "intervalle CUDA non mappé"):
            stages(capture)

    def test_changed_interval_is_rejected(self):
        capture = deepcopy(self.captures[4])
        capture["ranges"][0]["end"] += 1
        with self.assertRaisesRegex(ValueError, "intervalle discontinu"):
            stages(capture)

    def test_recipe_cannot_assert_warm_capture(self):
        recipe = deepcopy(self.recipe)
        warm = next(v for v in recipe["vulkan_variants"] if v["first_block"] == 2)
        warm["capture_ids"] = [2]
        with self.assertRaisesRegex(ValueError, "premier bloc 2 sans validation CUDA"):
            derive(self.captures, recipe)

    def test_recipe_cannot_replace_observed_order(self):
        recipe = deepcopy(self.recipe)
        recipe["vulkan_variants"][0]["stages"][2:4] = reversed(recipe["vulkan_variants"][0]["stages"][2:4])
        with self.assertRaisesRegex(ValueError, "ordre de la capture"):
            derive(self.captures, recipe)


if __name__ == "__main__":
    unittest.main()
