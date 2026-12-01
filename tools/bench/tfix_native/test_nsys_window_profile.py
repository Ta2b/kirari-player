"""Contrats du découpage d'un graphe temporel, sans GPU."""
import unittest

from nsys_window_profile import anchor, is_reformat, percentile, split_window


def items(names):
    return [{"name": name, "start": i * 10, "end": i * 10 + 7, "node": i}
            for i, name in enumerate(names)]


def tfix(name):
    return f"kirari::gpu::cuda::<unnamed>::{name}(kirari::gpu::cuda::TfixShape)"


class ProfileTests(unittest.TestCase):
    def test_only_exact_tfix_anchor(self):
        self.assertEqual(anchor(tfix("first_kernel")), "first_kernel")
        self.assertIsNone(anchor("some::first_kernel(OtherShape)"))

    def test_split_preserves_order_and_every_node(self):
        names = [tfix("first_kernel"), "block0", tfix("glue_kernel"), "block1",
                 tfix("glue_kernel"), "block2", tfix("conf_kernel"), "conv1", "Reformat",
                 tfix("blend_kernel"), tfix("half_out_kernel")]
        rows = items(names)
        split = split_window(list(reversed(rows)))
        self.assertEqual([r["name"] for r in split["head"]], ["conv1", "Reformat"])
        self.assertEqual([r for part in split.values() for r in part], rows)
        self.assertTrue(is_reformat("genericReformat::copyPackedKernel"))
        self.assertFalse(is_reformat("conv1"))

    def test_incomplete_and_extra_nodes_refused(self):
        names = [tfix("first_kernel"), "block0", tfix("glue_kernel"), "block1",
                 tfix("glue_kernel"), "block2", tfix("conf_kernel"), "head",
                 tfix("blend_kernel"), tfix("half_out_kernel")]
        self.assertIsNone(split_window(items(names[:-1])))
        self.assertIsNone(split_window(items(["unrelated", *names])))
        self.assertIsNone(split_window(items([*names, "unrelated"])))

    def test_percentile(self):
        self.assertEqual(percentile([9, 1, 5], .5), 5)
        self.assertAlmostEqual(percentile([0, 10], .95), 9.5)


if __name__ == "__main__":
    unittest.main()
