"""The FP32 reference of a shipped FP16 graph: the same graph, where every float16 tensor becomes float32.

The weights keep their value (a float16 is written exactly in float32): the reference therefore has the shipped
file's weights and all of the computation in FP32. It measures what computing in FP16 costs (activations, sums,
grids), not the rounding of the weights done at conversion; for that one, give the original graph to the bench
(--origin).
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


GRID, STEP = "grid_fp32", "step_fp32"  # the inputs split_grid adds


def split_grid(model):
    """The shipped v1 RIFE, whose warp grid (input planes 7 to 10: base and step) enters in FP32, by two inputs of
    its own. The graph casts these planes to FP32 before it warps, but after they came in with the FP16 frames:
    rounded, they move the picture by up to 0.16 px. The player's kernels recompute them in FP32
    (src/kernels/glsl/rife_fused.glsl). A graph of another shape comes back as is."""
    out = onnx.ModelProto()
    out.CopyFrom(model)
    g = out.graph
    split = next((n for n in g.node if n.op_type == "Split" and n.input[0] == g.input[0].name), None)
    if split is None or len(split.output) != 4:
        return out
    casts = [next((n for n in g.node if n.op_type == "Cast" and n.input[0] == plane), None)
             for plane in split.output[2:]]
    if any(c is None or c.attribute[0].i != F32 for c in casts):
        return out
    for cast, name in zip(casts, (GRID, STEP)):
        g.input.append(onnx.helper.make_tensor_value_info(name, F32, [1, 2, None, None]))
        cast.op_type, cast.input[0] = "Identity", name
        del cast.attribute[:]
    return out
