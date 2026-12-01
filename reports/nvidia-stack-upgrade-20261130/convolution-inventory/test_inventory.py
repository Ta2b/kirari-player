import unittest

from onnx import TensorProto, helper

from inventory import nodes


class GraphInventory(unittest.TestCase):
    def test_grouped_and_transposed_channel_layouts(self):
        w0 = helper.make_tensor("w0", TensorProto.FLOAT, [12, 4, 3, 3], [0.] * (12 * 4 * 9))
        w1 = helper.make_tensor("w1", TensorProto.FLOAT, [12, 7, 2, 2], [0.] * (12 * 7 * 4))
        graph = helper.make_graph([helper.make_node("Conv", ["x", "w0"], ["y"], group=2),
                                   helper.make_node("ConvTranspose", ["y", "w1"], ["z"], group=3)],
                                  "test", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, "H", None])],
                                  [], initializer=[w0, w1])
        conv, transposed = list(nodes(graph))
        self.assertEqual((conv["channels_in"], conv["channels_out"], conv["input_shape"]), (8, 12, [1, 8, "H", None]))
        self.assertEqual((transposed["channels_in"], transposed["channels_out"], transposed["kernel"]), (12, 21, [2, 2]))

    def test_quantized_weight_index_and_nested_identifier(self):
        w = helper.make_tensor("w", TensorProto.UINT8, [1, 2, 1, 1], [0, 0])
        sub = helper.make_graph([helper.make_node("QLinearConv", ["x", "xs", "xz", "w"], ["y"])], "sub", [], [])
        root = helper.make_graph([helper.make_node("If", ["cond"], ["y"], then_branch=sub)], "root", [], [],
                                 initializer=[w])
        [entry] = nodes(root)
        self.assertEqual((entry["id"], entry["channels_in"], entry["kernel"]), ("g/0:then_branch/0", 2, [1, 1]))

    def test_constant_weight_is_not_an_unknown_convolution(self):
        t = helper.make_tensor("w", TensorProto.FLOAT16, [1, 1, 2, 2], [0.] * 4)
        graph = helper.make_graph([helper.make_node("Constant", [], ["w"], value=t),
                                   helper.make_node("Conv", ["x", "w"], ["y"], name="/aligner/Conv")],
                                  "test", [], [])
        [entry] = nodes(graph)
        self.assertEqual((entry["scope"], entry["weight_shape"], entry["kernel"]), ("aligner", [1, 1, 2, 2], [2, 2]))


if __name__ == "__main__":
    unittest.main()
