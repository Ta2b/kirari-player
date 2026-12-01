import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from rewrite_deconv_subpixel import rewrite


def model(**changes):
    rng = np.random.default_rng(27)
    w = rng.normal(0, .5, (3, 2, 4, 4)).astype(np.float32)
    b = np.array([.3, -.7], dtype=np.float32)
    attrs = dict(kernel_shape=[4, 4], pads=[1, 1, 1, 1], strides=[2, 2]) | changes
    return helper.make_model(helper.make_graph(
        [helper.make_node('ConvTranspose', ['x', 'w', 'b'], ['y'], **attrs)],
        'test', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 3, 5, 7])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 2, 10, 14])],
        [numpy_helper.from_array(w, 'w'), numpy_helper.from_array(b, 'b')]),
        opset_imports=[helper.make_opsetid('', 16)], ir_version=9)


def evaluate(m, x):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sess = ort.InferenceSession(m.SerializeToString(), options, providers=['CPUExecutionProvider'])
    return sess.run(None, {'x': x})[0]


class SubpixelTest(unittest.TestCase):
    def test_weights_phases_and_borders(self):
        original = model()
        changed = rewrite(original)
        self.assertEqual(original.graph.node[-1].op_type, 'ConvTranspose')
        self.assertEqual([op.op_type for op in changed.graph.node], ['Conv', 'DepthToSpace'])
        onnx.checker.check_model(changed)
        rng = np.random.default_rng(11)
        for x in (rng.normal(size=(1, 3, 5, 7)).astype(np.float32),
                  np.ones((1, 3, 5, 7), np.float32), np.zeros((1, 3, 5, 7), np.float32)):
            np.testing.assert_allclose(evaluate(changed, x), evaluate(original, x), atol=1e-6, rtol=2e-6)
        for iy, ix in ((0, 0), (4, 6), (2, 3)):
            x = np.zeros((1, 3, 5, 7), np.float32)
            x[0, 1, iy, ix] = 1
            np.testing.assert_array_equal(evaluate(changed, x), evaluate(original, x))

    def test_refuses_unsupported_transposed_conv(self):
        for attrs in ({'strides': [1, 1]}, {'pads': [0, 0, 0, 0]},
                      {'output_padding': [1, 0]}, {'group': 3}, {'auto_pad': 'SAME_UPPER'}):
            with self.subTest(attrs=attrs), self.assertRaises(ValueError):
                rewrite(model(**attrs))


if __name__ == '__main__':
    unittest.main()
