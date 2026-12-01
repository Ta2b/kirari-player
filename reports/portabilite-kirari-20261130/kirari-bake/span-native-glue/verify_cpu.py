"""Rejeu Slang/C++ B8 contre un oracle Winograd vertical FP16 scalaire."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/bench/qualite"))
from fp32 import promote

C = 64
SOURCE_SHA = "b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c"
RGB_SHA = "53ad5d7fbd6363c475fab62d5340f59b0ac0e28b6e1fdea2e616020406c4cf9b"
CONVOLUTIONS = (
    "/block_8/c3_r/eval_conv/Conv", "/block_8/att_conv/Conv", "/conv_cat/Conv",
)
TAPS = {
    "c2": "/block_8/act1_1/Relu_output_0",
    "skip": "/block_7/Mul_output_0",
    "stem": "/conv_1/conv_1.1/eval_conv/Conv_output_0",
    "first_gate": "/block_1/Mul_output_0",
    "last_relu": "/block_8/act1/Relu_output_0",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bytes_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def packed_weights(c3, gate, cat):
    transform = np.array([[1, 0, 0], [.5, .5, .5], [.5, -.5, .5], [0, 0, 1]], dtype=np.float64)
    wino = np.einsum("pr,oirx->xpio", transform, c3.astype(np.float64)).astype(np.float32).astype("<f2")
    return wino, gate.T.astype("<f2"), cat.T.reshape(4, C, C).astype("<f2")


def actual(model_path, rgb_path, width, height):
    if sha(model_path) != SOURCE_SHA or sha(rgb_path) != RGB_SHA:
        raise ValueError("Le modèle ou l'image de la capture SPAN ne correspond pas")
    model = onnx.load(model_path)
    graph_nodes = {node.name: node for node in model.graph.node}
    original_order = (TAPS["stem"], "/block_8/Mul_output_0", TAPS["first_gate"], TAPS["last_relu"])
    if (tuple(graph_nodes["/Concat_3"].input) != original_order
            or graph_nodes[CONVOLUTIONS[0]].input[0] != TAPS["c2"]
            or list(graph_nodes["/block_8/Add"].input) != [TAPS["skip"], graph_nodes[CONVOLUTIONS[0]].output[0]]):
        raise ValueError("Topologie B8 différente")
    init = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    layers = [tuple(init[name] for name in graph_nodes[node].input[1:]) for node in CONVOLUTIONS]
    (c3, b3), (gate, bg), (cat, bc) = layers
    if tuple(w.shape for w in (c3, gate, cat)) != ((C, C, 3, 3), (C, C, 1, 1), (C, 4 * C, 1, 1)):
        raise ValueError("Poids B8 différents")
    model = promote(model)
    model.graph.ClearField("output")
    for value in TAPS.values():
        model.graph.output.append(helper.make_tensor_value_info(value, onnx.TensorProto.FLOAT, [1, C, height, width]))

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    session = ort.InferenceSession(model.SerializeToString(), opt, providers=["CPUExecutionProvider"])
    x, y = 436, 308
    picture = np.memmap(rgb_path, dtype="<f4", mode="r", shape=(1080, 1920, 3))
    crop = np.ascontiguousarray(picture[y:y + 2 * height, x:x + 2 * width, :].transpose(2, 0, 1)[None])
    result = session.run(list(TAPS.values()), {session.get_inputs()[0].name: crop})
    values = {key: np.ascontiguousarray(tensor[0].transpose(1, 2, 0), dtype="<f2")
              for key, tensor in zip(TAPS, result, strict=True)}
    return values, packed_weights(c3, gate[:, :, 0, 0], cat[:, :, 0, 0]), (b3, bg, bc), {
        "input_sha256": RGB_SHA, "model_sha256": SOURCE_SHA, "crop_xywh": [x, y, 2 * width, 2 * height],
        "taps": TAPS, "provider": session.get_providers(),
        "weights_sha256": [bytes_sha(weight) for weight, _ in layers],
        "biases_sha256": [bytes_sha(bias) for _, bias in layers],
    }


def dyadic(width, height):
    rng = np.random.default_rng(42)
    values = {key: (rng.integers(-4, 5, size=(height, width, C)) / 16).astype("<f2")
              for key in TAPS}
    c3 = (rng.integers(-1, 2, size=(C, C, 3, 3)) / 64).astype("<f2")
    cat = (rng.integers(-1, 2, size=(C, C * 4)) / 64).astype("<f2")
    g = np.zeros((C, C), dtype="<f2")
    return values, packed_weights(c3, g, cat), (
        np.zeros(C), np.resize(np.array([0, 16, -16]), C), np.zeros(C),
    ), {"kind": "synthetic dyadic; exact gating 0, +1, -1"}


def half_boundary(value):
    return value.astype(np.float16).astype(np.float32)


def mm_chunk(acc, lhs, rhs):
    """Produit FP32 K16 suivi d'un seul arrondi FP16, sans modèle SASS."""
    work = acc.copy()
    for channel in range(16):
        work += lhs[..., channel, None] * rhs[channel]
    with np.errstate(over="ignore"):
        return half_boundary(work)


def affine_1x1(lhs, matrix, acc):
    for start in range(0, C, 16):
        acc = mm_chunk(acc, lhs[..., start:start + 16], matrix[start:start + 16])
    return acc


def fixed_sum(value):
    return np.clip(np.where(np.isnan(value), 0.0, value), -65504, 65504)


def stored(value):
    return half_boundary(np.clip(np.where(np.isnan(value), 65504.0, value), -65504, 65504))


def oracle(values, weights, biases):
    w3, wg, wc = [array.astype(np.float32) for array in weights]
    b3, bg, bc = [bias.astype(np.float32) for bias in biases]
    height, width, _ = values["c2"].shape
    source = np.pad(values["c2"].astype(np.float32), ((1, 2), (1, 1), (0, 0)))
    rows = (height + 1) // 2
    moments = np.zeros((4, rows, width, C), dtype=np.float32)
    for dx in range(3):
        data = source[:, dx:dx + width]
        a, b, c, d = (data[dy:dy + 2 * rows:2] for dy in range(4))
        for point, transformed in enumerate((a - c, b + c, c - b, b - d)):
            moments[point] = affine_1x1(half_boundary(transformed), w3[dx, point], moments[point])
    m0, m1, m2, m3 = fixed_sum(moments)
    result = np.stack(((m0 + m1) + m2, (m1 - m2) - m3), axis=1).reshape(2 * rows, width, C)[:height]
    v32 = stored(result) + b3
    gate = fixed_sum(affine_1x1(half_boundary(v32), wg, np.zeros_like(v32))) + bg
    gate16 = stored((v32 + values["skip"].astype(np.float32)) * np.tanh(gate))
    out = np.zeros_like(v32)
    for lhs, coeff in zip((values["stem"], gate16, values["first_gate"], values["last_relu"]), wc, strict=True):
        out = affine_1x1(lhs.astype(np.float32), coeff, out)
    return stored(fixed_sum(out) + bc).astype("<f2")


def verify(replay, directory, source, params, mask):
    width, height, start, end, masked = params
    values, weights, biases, proof = source
    directory.mkdir()
    (directory / "params.bin").write_bytes(struct.pack("<5I", *params))
    for label, pixels in values.items():
        pixels.tofile(directory / f"{label}.f16")
    np.concatenate([weight.ravel() for weight in weights]).astype("<f2").tofile(directory / "weights.f16")
    np.concatenate(biases).astype("<f4").tofile(directory / "bias.f32")
    np.array(mask, dtype="<u4").tofile(directory / "mask.u32")
    subprocess.run([replay, directory, directory / "actual.f16"], check=True, timeout=30)
    actual = np.fromfile(directory / "actual.f16", dtype="<f2").reshape(height, width, C)
    expected = oracle(values, weights, biases)
    active = np.zeros((height, width), dtype=bool)
    active[start:end or height] = True
    if masked:
        tile = (np.arange(height)[:, None] // 8) * ((width + 31) // 32) + np.arange(width)[None, :] // 32
        active &= (np.array(mask, dtype="<u4")[tile // 32] >> (tile % 32)) & 1 != 0
    expected[~active] = values["stem"][~active]
    expected.tofile(directory / "expected.f16")
    diff = np.abs(actual.astype(np.float32) - expected)
    mismatch = actual.view("<u2") != expected.view("<u2")
    if mismatch.any() or not np.isfinite(actual).all():
        raise RuntimeError(f"Rejeu scalaire différent : {directory.name}: {mismatch.sum()} mots, max {diff.max()}")
    return {"case": directory.name, "params": list(params), "source": proof,
            "elements": actual.size, "updated_elements": int(active.sum()) * C,
            "outside_region_untouched": bool(not mismatch[~active].any()),
            "nonexact_words": int(mismatch.sum()), "max_abs": float(diff.max()),
            "input_tap_sha256": {name: bytes_sha(value) for name, value in values.items()},
            "output_sha256": bytes_sha(actual)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("capture_rgb", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    w, h = 35, 13
    base = dyadic(w, h)
    real = actual(args.model, args.capture_rgb, w, h)
    rows = [
        verify(args.replay, args.output / "dyadic", base, (w, h, 0, 0, 0), [0]),
        verify(args.replay, args.output / "actual", real, (w, h, 0, 0, 0), [0]),
        verify(args.replay, args.output / "actual-masked-band", real, (w, h, 3, 12, 1), [0b0101]),
    ]
    proof = {"scope": "scalar K16 model; no CUDA or Vulkan execution", "onnxruntime": ort.__version__,
             "numpy": np.__version__, "cases": rows}
    (args.output / "results.json").write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    main()
