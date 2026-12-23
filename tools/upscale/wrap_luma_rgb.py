#!/usr/bin/env python3
"""A ×2 model that only upscales the luma (ArtCNN) into an RGB model the player plays like SPAN.

  python3 -I tools/upscale/wrap_luma_rgb.py ArtCNN_C4F32.onnx 2x_ArtCNN_C4F32_rgb_fp16.onnx [--chroma cubic]
  python3 -I tools/upscale/wrap_luma_rgb.py ArtCNN_C4F16.onnx 2x_ArtCNN_C4F16_rgb_fp16.onnx [--chroma cubic]

The two shipped models come from Artoriuz/ArtCNN at commit 0837e53 (ONNX folder), wrapped with the default chroma;
the wrapper is deterministic: run again with onnx 1.23, it gives back the files of tools/upscale/models bit for bit
but for the producer's name, "ajp wrap_luma_rgb" in the shipped ones; their SHA-256 is therefore another.

Input and output like AnimeJaNai's SPANs: [1, 3, H, W] in FP16, R'G'B' between 0 and 1. Inside, in FP32: the luma
Y' (BT.709) goes through the network; the difference R'G'B' − Y' (the colour, without fine detail) is upscaled
bilinearly (default, the shipped model's) or bicubically (--chroma cubic, to measure against the Spline36 upsampling
with tools/bench/quality/chroma444.py before changing the shipped model), then added to the upscaled luma. The
original network is copied as is, nodes and weights prefixed "luma/". Needs the onnx package.
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

PREFIX = "luma/"
LUMA_709 = (0.2126, 0.7152, 0.0722)


def wrap(model: onnx.ModelProto, chroma: str = "linear") -> onnx.ModelProto:
    inner = model.graph
    if len(inner.input) != 1 or len(inner.output) != 1:
        raise SystemExit("the network must have one input and one output")
    dims = inner.input[0].type.tensor_type.shape.dim
    if len(dims) != 4 or dims[1].dim_value != 1:
        raise SystemExit("the network must take a single component, [1, 1, H, W]")
    rename = {inner.input[0].name: "y"}

    def name(n: str) -> str:
        return rename.get(n, PREFIX + n) if n else n

    nodes = [
        helper.make_node("Cast", ["input"], ["rgb"], to=TensorProto.FLOAT),
        helper.make_node("Conv", ["rgb", "luma_weights"], ["y"]),
        helper.make_node("Concat", ["y", "y", "y"], ["y3"], axis=1),
        helper.make_node("Sub", ["rgb", "y3"], ["chroma"]),
        helper.make_node("Resize", ["chroma", "", "scales"], ["chroma_up"], mode=chroma,
                         coordinate_transformation_mode="half_pixel",
                         **({"cubic_coeff_a": -0.5} if chroma == "cubic" else {})),
    ]
    for node in inner.node:
        copy = onnx.NodeProto()
        copy.CopyFrom(node)
        copy.name = PREFIX + node.name if node.name else ""
        copy.input[:] = [name(n) for n in node.input]
        copy.output[:] = [name(n) for n in node.output]
        nodes.append(copy)
    y_up = name(inner.output[0].name)
    nodes += [
        helper.make_node("Concat", [y_up, y_up, y_up], ["y_up3"], axis=1),
        helper.make_node("Add", ["chroma_up", "y_up3"], ["rgb_up"]),
        helper.make_node("Clip", ["rgb_up", "zero", "one"], ["rgb_clipped"]),
        helper.make_node("Cast", ["rgb_clipped"], ["output"], to=TensorProto.FLOAT16),
    ]
    initializers = [
        numpy_helper.from_array(np.array(LUMA_709, dtype=np.float32).reshape(1, 3, 1, 1), "luma_weights"),
        numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float32), "scales"),
        numpy_helper.from_array(np.array(0, dtype=np.float32), "zero"),
        numpy_helper.from_array(np.array(1, dtype=np.float32), "one"),
    ]
    for init in inner.initializer:
        copy = onnx.TensorProto()
        copy.CopyFrom(init)
        copy.name = name(init.name)
        initializers.append(copy)
    graph = helper.make_graph(
        nodes, "luma_rgb",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT16, [1, 3, "height", "width"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT16, [1, 3, "height2", "width2"])],
        initializers)
    opset = max(13, next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx")))
    out = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)],
                            producer_name="kirari wrap_luma_rgb")
    out.ir_version = model.ir_version
    onnx.checker.check_model(out)
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = "linear"
    if len(args) == 4 and args[2] == "--chroma" and args[3] in ("linear", "cubic"):
        mode, args = args[3], args[:2]
    if len(args) != 2:
        print(__doc__)
        sys.exit(2)
    onnx.save(wrap(onnx.load(args[0]), mode), args[1])
    print(f"written: {args[1]} (chroma {mode})")
