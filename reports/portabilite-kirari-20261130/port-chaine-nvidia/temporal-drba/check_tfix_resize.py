#!/usr/bin/env python3
"""Vérifie le Resize de l'encodeur TFix isolé à la frontière CUDA/IREE exacte."""
from __future__ import annotations

import hashlib
import json
import subprocess

import numpy as np
import onnx
import onnxruntime as ort

from inventory import VULKAN_INFO, specs
from prepare import HERE, SCRATCH, digest

OUT = HERE / "tfix-resize"


def fp32_bilinear(image, height, width):
    def axis(before, after):
        location = (np.arange(after, dtype=np.float32) + 0.5) * before / after - 0.5
        location = np.clip(location, 0, before - 1)
        lo = location.astype(np.int32)
        hi = np.minimum(lo + 1, before - 1)
        return lo, hi, location - lo.astype(np.float32)

    y0, y1, wy = axis(image.shape[-2], height)
    x0, x1, wx = axis(image.shape[-1], width)
    source = image.astype(np.float32)
    a = source[:, :, y0[:, None], x0]
    b = source[:, :, y0[:, None], x1]
    c = source[:, :, y1[:, None], x0]
    d = source[:, :, y1[:, None], x1]
    top = a + (b - a) * wx
    bottom = c + (d - c) * wx
    return (top + (bottom - top) * wy[:, None]).astype(np.float16)


def isolated_resize(file):
    raw = onnx.load(file, load_external_data=False)
    shaped = onnx.shape_inference.infer_shapes(raw, check_type=True, strict_mode=True, data_prop=True)
    resize = shaped.graph.node[-1]
    assert resize.op_type == "Resize" and resize.output[0] == shaped.graph.output[0].name
    assert len(resize.input) == 4 and resize.input[1] == resize.input[2] == ""
    src = next(v for v in shaped.graph.value_info if v.name == resize.input[0])
    dst = shaped.graph.output[0]
    x_shape, y_shape = ([t.dim_value for t in v.type.tensor_type.shape.dim] for v in (src, dst))
    assert x_shape == [1, 4, 270, 480] and y_shape == [1, 4, 540, 960]
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in resize.attribute}
    assert attrs["mode"] == b"linear" and attrs["coordinate_transformation_mode"] == b"half_pixel"
    sizes = onnx.numpy_helper.from_array(np.array(y_shape, np.int64), resize.input[3])
    graph = onnx.helper.make_graph([resize], "tfix_encoder_bilinear_2x", [src], [dst], initializer=[sizes])
    split = onnx.helper.make_model(graph, opset_imports=shaped.opset_import, ir_version=shaped.ir_version)
    onnx.checker.check_model(split)
    return split, x_shape, y_shape


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261130)
    fixture = rng.uniform(-0.75, 0.75, (1, 4, 270, 480)).astype(np.float16)
    expected = fp32_bilinear(fixture, 540, 960)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    ort.disable_telemetry_events()
    model_path = SCRATCH / "tfix_resize.onnx"
    result = {"scope": "Resize ONNX inchangé, tailles figées. Oracle ONNX Runtime CPU contre formule demi-pixel."
                       " Import Vulkan seul, aucune exécution GPU.",
              "ort": ort.__version__, "input_sha256": hashlib.sha256(fixture.tobytes()).hexdigest(),
              "result": {}}
    for model, stage, path, sha, _ in specs():
        if not model.startswith("tfix-") or stage != "encode":
            continue
        assert digest(path) == sha
        isolated, x_shape, y_shape = isolated_resize(path)
        onnx.save(isolated, model_path)
        engine = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        output, = engine.run(None, {engine.get_inputs()[0].name: fixture})
        assert list(output.shape) == y_shape and output.dtype == np.float16
        exact = int(np.count_nonzero(output.view(np.uint16) == expected.view(np.uint16)))
        error = np.abs(output.astype(np.float32) - expected.astype(np.float32))
        imports = {}
        for flavor, flags in [("direct", []), ("cooperative", ["--matrices"])]:
            command = [str(VULKAN_INFO), str(model_path), "--vulkan", *flags]
            proc = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
            log = OUT / (model + "-" + flavor + ".log")
            log.write_text(proc.stdout + proc.stderr)
            assert proc.returncode == 0 and "Après la préparation Vulkan" in proc.stdout
            imports[flavor] = str(log.relative_to(HERE))
        result["result"][model] = {"original_sha256": sha, "resize_sha256": digest(model_path),
                                  "shape_input": x_shape, "shape_output": y_shape,
                                  "matched_binary16": exact, "codes": output.size, "max_abs": float(error.max()),
                                  "vulkan_import": imports}
        print(model, exact, "/", output.size, "max", error.max(), flush=True)
    (HERE / "tfix-resize-receipt.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
