import unittest

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from rife_batch_model import batch_model


class BatchModelTest(unittest.TestCase):
    def test_two_distinct_inputs_keep_their_own_results(self):
        model = helper.make_model(helper.make_graph([
            helper.make_node('Conv', ['x', 'w'], ['y'], kernel_shape=[1, 1])], 'test',
            [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 3, 5, 7])],
            [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 2, 5, 7])],
            [numpy_helper.from_array(np.arange(6, dtype=np.float32).reshape(2, 3, 1, 1), 'w')]),
            opset_imports=[helper.make_opsetid('', 16)], ir_version=9)
        changed = batch_model(model, 2)
        self.assertEqual(model.graph.input[0].type.tensor_type.shape.dim[0].dim_value, 1)
        rng = np.random.default_rng(3)
        value = rng.uniform(-1, 1, (2, 3, 5, 7)).astype(np.float32)
        def run(m, x):
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            return ort.InferenceSession(m.SerializeToString(), options, providers=['CPUExecutionProvider']).run(None, {'x': x})[0]
        np.testing.assert_allclose(run(changed, value), np.concatenate([run(model, x[None]) for x in value]),
                                   atol=1e-6, rtol=1e-6)

    def test_refuses_cross_batch_graph(self):
        model = helper.make_model(helper.make_graph([
            helper.make_node('ReduceMean', ['x'], ['y'], axes=[0], keepdims=1)], 'test',
            [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 3, 5, 7])],
            [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 3, 5, 7])]),
            opset_imports=[helper.make_opsetid('', 16)], ir_version=9)
        with self.assertRaises(ValueError):
            batch_model(model, 2)


if __name__ == '__main__':
    unittest.main()
