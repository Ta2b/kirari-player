"""Contrôle du tuilage et du chemin Slang/C++ des deux formes coopératives."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "span-native-conv"))
from check import C, HEIGHT, WIDTH, fixture
from verify_cpu import RGB_SHA, SOURCE_SHA, promote, sha


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_tensor_coverage(params, mask, n):
    w, h, first, end, masked = params
    hits = np.zeros((h, w, C), dtype="<u2")
    gx, gy, gz = (w + 15) // 16, (end - (first & ~1) + 1) // 2, C // n
    for co0 in range(0, C, n):
        for y in range(first & ~1, end, 2):
            for x0 in range(0, w, 16):
                tile = (y // 8) * ((w + 31) // 32) + x0 // 32
                require(min(x0 + 15, w - 1) // 32 == x0 // 32, "Un bloc traverse une tuile de masque")
                if masked and not (int(mask[tile // 32]) >> (tile % 32)) & 1:
                    continue
                require(not (y % 2), "Paire Winograd désalignée")
                for yy in (y, y + 1):
                    if first <= yy < end:
                        hits[yy, x0:x0 + 16, co0:co0 + n] += 1
    wanted = np.zeros_like(hits)
    wanted[first:end] = 1
    if masked:
        yy, xx = np.indices((h, w))
        words = yy // 8 * ((w + 31) // 32) + xx // 32
        enabled = (mask[words // 32] >> (words % 32)) & 1
        wanted *= enabled.astype(np.uint16)[..., None]
    require(np.array_equal(wanted, hits), "Adresses de sortie répétées ou absentes")
    return {"grid": [gx, gy, gz], "writes": int(hits.sum())}


def correct_inputs(model, taps, rgb):
    view = promote(model)
    view.graph.ClearField("output")
    for tensor in taps:
        view.graph.output.append(helper.make_tensor_value_info(tensor, onnx.TensorProto.FLOAT, [1, C, HEIGHT, WIDTH]))
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    sess = ort.InferenceSession(view.SerializeToString(), opt, providers=["CPUExecutionProvider"])
    x, y = 436, 308
    raw = np.memmap(rgb, dtype="<f4", mode="r", shape=(1, 3, 1080, 1920))
    crop = np.ascontiguousarray(raw[:, :, y:y + HEIGHT * 2, x:x + WIDTH * 2])
    result = sess.run(taps, {sess.get_inputs()[0].name: crop})
    return [np.ascontiguousarray(t[0].transpose(1, 2, 0), dtype="<f2") for t in result]


def compare_case(args, name, data, weight, bias, rows, word=None):
    item = fixture(args.out, name, args.scalar, data, weight, bias, rows, word)
    folder = args.out / name
    params = struct.unpack("<5I", (folder / "params.bin").read_bytes())
    mask = np.fromfile(folder / "mask.u32", dtype="<u4")
    reference = (folder / "expected.f16").read_bytes()
    item["tiles"] = {}
    for n in (8, 16):
        coverage = verify_tensor_coverage(params, mask, n)
        actual = folder / f"n{n}.f16"
        exe = args.build / f"n{n}/replay_cpu"
        subprocess.run([exe, folder, actual], check=True)
        require(actual.read_bytes() == reference, f"Disposition coopérative différente : {name}/N{n}")
        item["tiles"][f"n{n}"] = {**coverage, "different_words": 0, "sha256": sha(actual)}
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "scalar", "model", "capture_weights", "out"):
        parser.add_argument(name, type=Path)
    p = parser.parse_args()
    require(sha(p.model) == SOURCE_SHA and sha(p.capture_weights / "X.raw") == RGB_SHA,
            "Modèle ou image authentique différents")
    model = onnx.load(p.model)
    all_nodes = {n.name: n for n in model.graph.node}
    init = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    layers = []
    for block in range(1, 9):
        for layer in ("c1", "c2"):
            node = all_nodes[f"/block_{block}/{layer}_r/eval_conv/Conv"]
            w, b = [init[n] for n in node.input[1:]]
            name = f"{layer}-{block}"
            rw, rb = (p.capture_weights / f"{prefix}_{layer}_{block}.raw" for prefix in ("W", "B"))
            require(np.array_equal(w, np.fromfile(rw, dtype="<f4").reshape(w.shape)) and
                    np.array_equal(b, np.fromfile(rb, dtype="<f4")), f"Dump CUDA différent : {name}")
            layers.append((name, node.input[0], w, b))
    taps = list(dict.fromkeys(layer[1] for layer in layers))
    inputs = dict(zip(taps, correct_inputs(model, taps, p.capture_weights / "X.raw"), strict=True))
    cases = [compare_case(p, name, inputs[tap], w, b, (0, HEIGHT)) for name, tap, w, b in layers]
    _, tap, w, b = layers[-1]
    cases.append(compare_case(p, "c2-8-masked-band", inputs[tap], w, b, (3, 12), 0b1001))
    rng = np.random.default_rng(42)
    x = (rng.integers(-4, 5, size=(HEIGHT, WIDTH, C)) / 16).astype("<f2")
    w = (rng.integers(-1, 2, size=(C, C, 3, 3)) / 64).astype("<f2")
    cases.append(compare_case(p, "dyadic", x, w, np.zeros(C, dtype="<f4"), (0, HEIGHT)))
    print(json.dumps({"captured_symbol": "vertical::convolution<64,false,true,true,false>",
                      "captured_calls_c1_c2": 80, "model_sha256": SOURCE_SHA, "rgb_sha256": RGB_SHA,
                      "rgb_layout": "NCHW FP32 [1,3,1080,1920]", "crop_xywh": [436, 308, 70, 26],
                      "source": "ORT CPU FP32 aux frontières des 16 C1/C2, converties HWC FP16",
                      "comparison": "cooperative-shaped scalar vs scalar shader and independent NumPy",
                      "shaders": {f"n{n}": sha(p.build / f"n{n}/vertical-relu.spv") for n in (8, 16)},
                      "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
