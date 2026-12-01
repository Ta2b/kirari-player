#!/usr/bin/env python3
"""Produit le pack CUDA exact de la tête B4 et une fixture indépendante de forme réduite."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


MODEL_SHA = "50b6112231c6142e985d45a6813efa3600c8018bad7ede0fb7186fa67ecc6810"
WIDTH, HEIGHT, CIN, COUT, PADDED = 7, 5, 32, 52, 64


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_weights(path):
    if sha(path) != MODEL_SHA:
        raise ValueError("partition B4 différente du modèle CUDA authentifié")
    model = onnx.load(path)
    node, = (node for node in model.graph.node if node.name == "/block4/lastconv/lastconv.0/ConvTranspose")
    attr = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    if node.op_type != "ConvTranspose" or attr["strides"] != [2, 2] or attr["pads"] != [1] * 4 or \
            attr["kernel_shape"] != [4, 4] or attr.get("group", 1) != 1 or attr.get("output_padding", [0, 0]) != [0, 0]:
        raise ValueError(f"géométrie de la transposée B4 différente : {attr}")
    initializers = {v.name: v for v in model.graph.initializer}
    weights, bias = (numpy_helper.to_array(initializers[name]) for name in node.input[1:])
    if weights.shape != (CIN, COUT, 4, 4) or bias.shape != (COUT,) or weights.dtype != np.float16:
        raise ValueError("forme ou précision des poids B4 différentes")
    return weights, bias


def cuda_pack(weights, bias):
    words = []
    for phase in range(4):
        py, px = divmod(phase, 2)
        for tile in range(PADDED // 32):
            for tap in range(4):
                ty, tx = divmod(tap, 2)
                plane = weights[:, :, 3-py-2*ty, 3-px-2*tx].view("<u2")
                for block in (0, 16):
                    for pair in range(2):
                        for lane in range(32):
                            g, t = divmod(lane, 4)
                            for j in range(2):
                                n = 32 * tile + (2 * pair + j) * 8 + g
                                for k in (block + 2*t, block + 2*t + 8):
                                    words.append(int(plane[k, n]) | (int(plane[k+1, n]) << 16) if n < COUT else 0)
    words = np.array(words, dtype="<u4")
    if words.shape != (16384,):
        raise AssertionError(words.shape)
    padded_bias = np.zeros((4, PADDED), dtype="<f4")
    padded_bias[:, :COUT] = bias
    return words, padded_bias


def expected(activation, acc, weights, bias):
    # Géométrie ONNX indépendante du rangement CUDA des phases et des fragments.
    # Pour Y(y,x), l'entrée est (y+pad-ky)/2, (x+pad-kx)/2 lorsque ces indices sont entiers.
    motion = np.empty((5, 4*HEIGHT, 4*WIDTH), dtype="<f2")
    y = np.zeros((2*HEIGHT, 2*WIDTH, 20), dtype=np.float16)
    for oy in range(2 * HEIGHT):
        for ox in range(2 * WIDTH):
            sums = np.zeros(20, dtype=np.float32)
            for ky in reversed(range(4)):
                dy = oy + 1 - ky
                if dy % 2:
                    continue
                for kx in reversed(range(4)):
                    dx = ox + 1 - kx
                    if dx % 2 or not (0 <= dx//2 < WIDTH and 0 <= dy//2 < HEIGHT):
                        continue
                    source = activation[dy//2, dx//2].astype(np.float32)
                    for begin in (0, 16):
                        terms = source[begin:begin+16, None] * weights[begin:begin+16, :20, ky, kx].astype(np.float32)
                        sums = (sums + np.add.accumulate(terms, axis=0)[-1]).astype(np.float16).astype(np.float32)
            y[oy, ox] = (sums + bias[:20].astype(np.float32)).astype(np.float16)
    # Le DepthToSpace CRD se déplie après l'arrondi du biais.
    z = y.reshape(2*HEIGHT, 2*WIDTH, 5, 2, 2).transpose(2, 0, 3, 1, 4).reshape(5, 4*HEIGHT, 4*WIDTH)
    motion[:4] = z[:4].astype(np.float32) + acc.transpose(2, 0, 1).astype(np.float32)
    motion[4] = 1 / (1 + np.exp(-z[4].astype(np.float32)))
    return motion[:4], motion[4:]


def prepare(model, out):
    weights, bias = load_weights(model)
    pack, padded_bias = cuda_pack(weights, bias)
    rng = np.random.default_rng(20261201)
    a = (rng.integers(-32, 33, (HEIGHT, WIDTH, CIN)) / 256).astype("<f2")
    x = (rng.integers(-32, 33, (4*HEIGHT, 4*WIDTH, 4)) / 256).astype("<f2")
    flow, mask = expected(a, x, weights, bias)
    out.mkdir(parents=True, exist_ok=False)
    files = {"activation.f16": a, "cuda_weights.u32": pack, "bias.f32": padded_bias, "accumulated.f16": x,
             "expected-flow.f16": flow, "expected-mask.f16": mask}
    for name, array in files.items():
        array.tofile(out / name)
    receipt = {"source_sha256": MODEL_SHA, "activation_hwc": list(a.shape), "dispatch": [1, 1, 4],
               "weight_words": int(pack.size), "accumulated_pitch": 4,
               "sha256": {name: sha(out / name) for name in files}}
    (out / "fixture.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.model, args.out)
