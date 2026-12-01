"""Recrée la frontière B3/C1 de SPAN et les oracles directs C1 puis C2."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "span-native-glue"))
from verify_cpu import RGB_SHA, SOURCE_SHA, promote, sha


SHAPES = {"odd": (17, 13), "real": (960, 540)}


def activation(model, capture, tap, shape):
    w, h = SHAPES[shape]
    x, y = (436, 308) if shape == "odd" else (0, 0)
    view = promote(model)
    view.graph.ClearField("output")
    view.graph.output.append(helper.make_tensor_value_info(tap, onnx.TensorProto.FLOAT, [1, 64, h, w]))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(view.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    raw = np.memmap(capture, dtype="<f4", mode="r", shape=(1, 3, 1080, 1920))
    crop = np.ascontiguousarray(raw[:, :, y:y + 2 * h, x:x + 2 * w])
    result = session.run([tap], {session.get_inputs()[0].name: crop})[0]
    return np.ascontiguousarray(result[0].transpose(1, 2, 0), dtype="<f2")


def direct(x, weight, bias, out):
    """Produit FP64 indépendant sur la grille directe OIHW avec zéros."""
    h, w, _ = x.shape
    padded = np.pad(x.astype(np.float64), ((1, 1), (1, 1), (0, 0)))
    ref = np.memmap(out, mode="w+", dtype="<f2", shape=x.shape)
    kernel = weight.astype(np.float64)
    for y0 in range(0, h, 16):
        rows = min(h - y0, 16)
        result = np.zeros((rows * w, 64), np.float64)
        for ky in range(3):
            for kx in range(3):
                rhs = np.ascontiguousarray(kernel[:, :, ky, kx].T)
                tile = padded[y0 + ky:y0 + ky + rows, kx:kx + w].reshape(-1, 64)
                result += tile @ rhs
        ref[y0:y0 + rows] = np.clip(result + bias, 0.0, 65504.0).reshape(rows, w, 64)
    ref.flush()
    return ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("shape", choices=SHAPES)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rgb = args.capture / "X.raw"
    if sha(args.model) != SOURCE_SHA or sha(rgb) != RGB_SHA:
        raise ValueError("Origine ONNX ou film différente")
    model = onnx.load(args.model)
    nodes = {node.name: node for node in model.graph.node}
    tensors = {tensor.name: numpy_helper.to_array(tensor) for tensor in model.graph.initializer}
    blocks = [nodes[f"/block_3/c{n}_r/eval_conv/Conv"] for n in (1, 2)]
    x = activation(model, rgb, blocks[0].input[0], args.shape)
    if not np.isfinite(x).all():
        raise ValueError("Entrée de fixture non finie")
    args.out.mkdir(parents=True)
    x.tofile(args.out / "x.f16")
    for n, node in enumerate(blocks, 1):
        weight, bias = (tensors[name] for name in node.input[1:])
        from_capture = np.fromfile(args.capture / f"W_c{n}_3.raw", dtype="<f4").reshape(weight.shape)
        bias_from_capture = np.fromfile(args.capture / f"B_c{n}_3.raw", dtype="<f4")
        if not np.array_equal(weight, from_capture) or not np.array_equal(bias, bias_from_capture):
            raise ValueError(f"Poids ONNX et capture différents pour C{n}")
        half = weight.astype("<f2")
        if not np.array_equal(weight, half):
            raise ValueError(f"Poids directs hors FP16 C{n}")
        half.transpose(2, 3, 1, 0).tofile(args.out / f"c{n}.weights.f16")
        bias.astype("<f4").tofile(args.out / f"c{n}.bias.f32")
        x = direct(x, weight, bias, args.out / f"c{n}.ref.f16")
    manifest = {"shape": args.shape, "size_wh": SHAPES[args.shape], "model_sha256": SOURCE_SHA,
                "rgb_sha256": RGB_SHA, "activation": blocks[0].input[0],
                "oracle": "Convolution directe FP64 OIHW, ReLU et stockage FP16 à chaque frontière",
                "files": {p.name: sha(p) for p in sorted(args.out.iterdir())}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
