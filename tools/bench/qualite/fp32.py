"""The FP32 reference of a shipped FP16 graph: the same graph, where every float16 tensor becomes float32.

The weights keep their value (a float16 is written exactly in float32): the reference therefore has the shipped
file's weights and all of the computation in FP32. It measures what computing in FP16 costs (activations, sums,
grids), not the rounding of the weights done at conversion; for that one, give the original graph to the bench
(--origine).
"""
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

F16, F32 = TensorProto.FLOAT16, TensorProto.FLOAT


def _tensor(t):
    if t.data_type == F16:
        t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32), t.name))


def _types(values):
    for v in values:
        if v.type.tensor_type.elem_type == F16:
            v.type.tensor_type.elem_type = F32


def _graph(g):
    for t in g.initializer:
        _tensor(t)
    _types(g.input)
    _types(g.output)
    _types(g.value_info)
    for node in g.node:
        for a in node.attribute:
            if node.op_type == "Cast" and a.name == "to" and a.i == F16:
                a.i = F32
            if a.type == onnx.AttributeProto.TENSOR:
                _tensor(a.t)
            elif a.type == onnx.AttributeProto.TENSORS:
                for t in a.tensors:
                    _tensor(t)
            elif a.type == onnx.AttributeProto.GRAPH:
                _graph(a.g)
            elif a.type == onnx.AttributeProto.GRAPHS:
                for sub in a.graphs:
                    _graph(sub)


def promote(model):
    """A copy of the model, entirely in float32."""
    out = onnx.ModelProto()
    out.CopyFrom(model)
    _graph(out.graph)
    return out


def has_fp16(model):
    g = model.graph
    return any(t.data_type == F16 for t in g.initializer) or any(
        v.type.tensor_type.elem_type == F16 for v in list(g.input) + list(g.output))


def promoted_bytes(path):
    """The FP32 graph of this file, serialised for ONNX Runtime."""
    return promote(onnx.load(path)).SerializeToString()
