"""Contrôle du port C3/attention/résidu sur les sept blocs de la capture CUDA."""
import argparse
import ctypes
import ctypes.util
import hashlib
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
import onnx
from onnx import numpy_helper

from check import C, HEIGHT, WIDTH, cuda_pack, transform
from check_c2 import kernel_calls, require, t1_activations
from verify_cpu import RGB_SHA, SOURCE_SHA, affine_1x1, fixed_sum, half_boundary, sha, stored

SYMBOL = "_ZN6kirari3gpu4cuda11span_native8vertical11convolutionILi64ELb1ELb1ELb1ELb0EEEvNS2_6ParamsE"


def captured_gates(bridge, recipe, trace):
    c2 = kernel_calls(bridge, recipe, trace)
    graph = next(row for row in map(json.loads, trace.read_text().splitlines()) if row["id"] == 3)
    nodes = {row["id"]: row for row in graph["nodes"]}
    cuda = json.loads(bridge.read_text())["cuda"]
    calls = {block: [] for block in range(1, 8)}
    operands = json.loads(recipe.read_text())["dispatches"]
    require(len(operands) == len(cuda["nodes"]), "Recette incomplète")
    for staged, spec in zip(cuda["nodes"], operands, strict=True):
        if staged["op"] != "c3_gate":
            continue
        block, wave = staged["block"], staged["wave"]
        first, end = staged["rows"]
        launch = {"grid": [30, 1 + (end - 1 - (first & ~3)) // 4, 1],
                  "block": [128, 1, 1], "shared_bytes": 29376}
        node = nodes[staged["id"]]
        require(staged["reads"] == spec["reads"] and staged["writes"] == spec["writes"] and
                staged["reads"][0] == "T2" and len(staged["reads"]) == 2 and len(staged["writes"]) == 1 and
                staged["reads"][1] != staged["writes"][0] and spec["op"] == staged["op"] and
                spec["model_block"] == block and spec["wave"] == wave and spec["rows"] == [first, end] and
                node["type"] == "kernel" and node["symbol"] == SYMBOL and node["query_error"] == 0 and
                node["launch"] == launch == spec["launch"] and c2[block][wave]["node_id"] + 1 == node["id"],
                f"Lancement C3 différent : {node['id']}")
        calls[block].append({"node_id": node["id"], "wave": wave, "rows": [first, end], "launch": launch,
                             "reads": staged["reads"], "writes": staged["writes"], "onnx_operands": spec["onnx_operands"]})
    for stages in calls.values():
        require([r["wave"] for r in stages] == list(range(5)) and stages[0]["rows"][0] == 0 and
                stages[-1]["rows"][1] == 540 and all(a["rows"][1] == b["rows"][0]
                for a, b in zip(stages, stages[1:])), "Bandes C3 discontinues")
        require(all(a["onnx_operands"] == stages[0]["onnx_operands"] for a in stages),
                "Les poids C3 changent pendant les bandes")
    return calls


def layer(nodes, init, block, capture):
    prefix = f"/block_{block}"
    c3 = nodes[f"{prefix}/c3_r/eval_conv/Conv"]
    gate = nodes[f"{prefix}/att_conv/Conv"]
    skip, branch = nodes[f"{prefix}/Add"].input
    require(branch == c3.output[0] == gate.input[0] and
            c3.input[0] == nodes[f"{prefix}/act1_1/Relu"].output[0] and
            skip == nodes[f"{prefix}/c1_r/eval_conv/Conv"].input[0], f"Frontière C3 différente : {block}")
    layers = []
    for kind, node, shape in (("c3", c3, (C, C, 3, 3)), ("attention", gate, (C, C, 1, 1))):
        weight, bias = (init[n] for n in node.input[1:])
        require(weight.shape == shape and bias.shape == (C,), f"Forme des poids différente : {node.name}")
        wf, bf = capture / f"W_{kind}_{block}.raw", capture / f"B_{kind}_{block}.raw"
        require(np.array_equal(weight, np.fromfile(wf, dtype="<f4").reshape(shape)) and
                np.array_equal(bias, np.fromfile(bf, dtype="<f4")), f"Poids exportés différents : {node.name}")
        hashes = {"weights_f32_sha256": sha(wf), "bias_f32_sha256": sha(bf),
                  "weights_onnx_sha256": hashlib.sha256(weight.tobytes()).hexdigest(),
                  "bias_onnx_sha256": hashlib.sha256(bias.tobytes()).hexdigest()}
        layers.append((node.name, weight, bias, hashes))
    return c3.input[0], skip, layers


def oracle(t2, residual, w3, w1, b3, b1):
    samples = np.pad(t2.astype(np.float32), ((1, 2), (1, 1), (0, 0)))
    pairs = (HEIGHT + 1) // 2
    acc = np.zeros((4, pairs, WIDTH, C), dtype=np.float32)
    for dx in range(3):
        data = samples[:, dx:dx + WIDTH]
        a, b, c, d = (data[dy:dy + 2 * pairs:2] for dy in range(4))
        for point, v in enumerate((a - c, b + c, c - b, b - d)):
            acc[point] = affine_1x1(half_boundary(v), w3[dx, point].astype(np.float32), acc[point])
    a, b, c, d = fixed_sum(acc)
    inverse = np.empty((pairs * 2, WIDTH, C), dtype=np.float32)
    inverse[0::2] = (a + b) + c
    inverse[1::2] = (b - c) - d
    v32 = stored(inverse[:HEIGHT]) + b3.astype(np.float32)
    gate = fixed_sum(affine_1x1(half_boundary(v32), w1.astype(np.float32), np.zeros_like(v32)))
    return v32 + residual.astype(np.float32), gate + b1.astype(np.float32)


def cxx_tanh(value):
    tanhf = ctypes.CDLL(ctypes.util.find_library("m")).tanhf
    tanhf.argtypes = [ctypes.c_float]
    tanhf.restype = ctypes.c_float
    return np.fromiter((tanhf(float(x)) for x in value.flat), dtype=np.float32,
                       count=value.size).reshape(value.shape)


def fixture(root, name, replay, cuda, t2, residual, w3, b3, w1, b1, band=(0, HEIGHT), mask=None):
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = band
    (out / "params.bin").write_bytes(struct.pack("<5I", WIDTH, HEIGHT, lo, hi, mask is not None))
    (out / "mask.u32").write_bytes(struct.pack("<I", mask or 0))
    k3 = transform(w3)
    k1 = w1[:, :, 0, 0].T.astype("<f2")
    seed = np.full((HEIGHT, WIDTH, C), -946.0, dtype="<f2")
    expected = seed.copy()
    active = np.zeros((HEIGHT, WIDTH), dtype=bool)
    active[lo:hi] = True
    if mask is not None:
        yy, xx = np.indices(active.shape)
        tile = yy // 8 * ((WIDTH + 31) // 32) + xx // 32
        active &= (mask >> tile) & 1 != 0
    residual32, attention = oracle(t2, residual, k3, k1, b3, b1)
    expected[active] = stored(residual32 * cxx_tanh(attention))[active]
    alternative = seed.copy()
    alternative[active] = stored(residual32 * np.tanh(attention))[active]
    t2.tofile(out / "stem.f16")
    residual.tofile(out / "skip.f16")
    seed.tofile(out / "seed.f16")
    w3.transpose(0, 2, 3, 1).astype("<f2").tofile(out / "weight-cuda-source.f16")
    w1[:, :, 0, 0].astype("<f2").tofile(out / "attention-source.f16")
    cuda_pack(k3).tofile(out / "weights.u32")
    cuda_pack(k1).tofile(out / "attention-weights.u32")
    b3.astype("<f4").tofile(out / "bias.f32")
    b1.astype("<f4").tofile(out / "attention-bias.f32")
    expected.tofile(out / "expected.f16")
    subprocess.run([replay, out, out / "actual.f16"], check=True)
    packed = subprocess.check_output([cuda, out, "--verify-pack"], text=True).strip()
    require(packed == "mots_poids_cuda_exacts=24576 mots_porte_cuda_exacts=2048", "Prévol pack CUDA différent")
    result = np.fromfile(out / "actual.f16", dtype="<f2").reshape(expected.shape)
    different = int(np.count_nonzero(expected.view("<u2") != result.view("<u2")))
    error = float(np.max(np.abs(expected.astype(np.float32) - result.astype(np.float32))))
    require(different == 0, f"{name}: {different} mots différents, écart maximal {error}")
    return {"case": name, "rows": list(band), "compared": result.size, "different": different,
            "updated": int(np.count_nonzero(active)) * C, "max_abs": error,
            "numpy_vector_tanh_words_different": int(np.count_nonzero(alternative.view("<u2") != result.view("<u2"))),
            "numpy_vector_tanh_max_abs": float(np.max(np.abs(alternative.astype(np.float32) - result.astype(np.float32)))),
            "c3_weight_pack_sha256": sha(out / "weights.u32"),
            "attention_weight_pack_sha256": sha(out / "attention-weights.u32")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "cuda", "shader", "model", "capture", "bridge", "recipe", "trace", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--from-c2", type=Path, help="Fixture réelle du bloc 7 du rejeu C2 Slang")
    p = parser.parse_args()
    require(sha(p.model) == SOURCE_SHA and sha(p.capture / "X.raw") == RGB_SHA,
            "Modèle ou image authentique différent")
    calls = captured_gates(p.bridge, p.recipe, p.trace)
    model = onnx.load(p.model)
    nodes = {n.name: n for n in model.graph.node}
    init = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    layers = [layer(nodes, init, block, p.capture) for block in calls]
    inputs = t1_activations(model, [tensor for row in layers for tensor in row[:2]], p.capture / "X.raw")
    cases = []
    for block, (t2_tap, residual_tap, layers_block) in enumerate(layers, 1):
        for (node, _, _, hashes), op in zip(layers_block, calls[block][0]["onnx_operands"], strict=True):
            require(op["node"] == node and op["weights_sha256"] == hashes["weights_onnx_sha256"] and
                    op["bias_sha256"] == hashes["bias_onnx_sha256"], f"Poids de la recette différents : {block}")
        (c3, w3, b3, c3_hash), (gate, w1, b1, gate_hash) = layers_block
        result = fixture(p.out, f"block-{block}", p.cpu, p.cuda, inputs[2 * (block - 1)], inputs[2 * block - 1],
                         w3, b3, w1, b1)
        cases.append({
            "block": block, "c3_node": c3, "attention_node": gate, "t2_cut": t2_tap, "residual_cut": residual_tap,
            "c3_hashes": c3_hash, "attention_hashes": gate_hash, "cpu_comparison": result,
            "captured_launches": calls[block],
        })
    (_, w3, b3, _), (_, w1, b1, _) = layers[-1][2]
    masked = fixture(p.out, "block-7-masked-band", p.cpu, p.cuda, *inputs[-2:], w3, b3, w1, b1, (3, 12), 0b1001)
    linked = None
    if p.from_c2:
        cold = np.fromfile(p.from_c2 / "expected.f16", dtype="<u2").reshape(HEIGHT, WIDTH, C)
        produced = np.fromfile(p.from_c2 / "actual.f16", dtype="<u2").reshape(cold.shape)
        require(np.array_equal(cold, produced), "Le C2 amont ne reproduit pas l'oracle")
        linked = fixture(p.out, "block-7-from-c2", p.cpu, p.cuda, produced.view("<f2"), inputs[-1],
                         w3, b3, w1, b1)
    rng = np.random.default_rng(42)
    a, b = [(rng.integers(-4, 5, size=(HEIGHT, WIDTH, C)) / 16).astype("<f2") for _ in range(2)]
    w3 = (rng.integers(-1, 2, size=(C, C, 3, 3)) / 64).astype("<f2")
    w1 = np.zeros((C, C, 1, 1), dtype="<f2")
    dyadic = fixture(p.out, "dyadic", p.cpu, p.cuda, a, b, w3, np.zeros(C), w1, np.resize([0., 16., -16.], C))
    print(json.dumps({"capture": 3, "symbol": SYMBOL, "trace_sha256": sha(p.trace),
                      "recipe_sha256": sha(p.recipe), "shader_sha256": sha(p.shader),
                      "model_sha256": SOURCE_SHA, "rgb_sha256": RGB_SHA,
                      "crop_xywh": [436, 308, WIDTH * 2, HEIGHT * 2],
                      "source": "ORT CPU FP32 T2 et résidu, convertis en HWC FP16",
                      "cpu_tanh": "libm tanhf pour l'oracle exact, comparaison NumPy tanh indépendante en plus",
                      "cases": cases, "masked_band": masked, "dyadic": dyadic, "chain_from_c2": linked}, indent=2))


if __name__ == "__main__":
    main()
