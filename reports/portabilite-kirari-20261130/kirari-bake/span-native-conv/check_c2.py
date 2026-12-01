"""Vérifie C2/ReLU sur les huit jeux de poids et les 40 lancements du graphe CUDA."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

from check import C, HEIGHT, WIDTH, fixture
from verify_cpu import RGB_SHA, SOURCE_SHA, promote, sha

SYMBOL = "_ZN6kirari3gpu4cuda11span_native8vertical11convolutionILi64ELb0ELb1ELb1ELb0EEEvNS2_6ParamsE"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def kernel_calls(bridge, recipe, trace):
    cuda = json.loads(bridge.read_text())["cuda"]
    require(cuda["graph"] == 3 and cuda["trace_sha256"] == sha(trace) and cuda["recipe_sha256"] == sha(recipe),
            "Recette ou graphe CUDA différent")
    recipes = json.loads(recipe.read_text())
    require(recipes["shape_hwc"] == [540, 960, C] and recipes["model_sha256"] == SOURCE_SHA,
            "Profil ou modèle CUDA différent")
    graph = next(row for row in map(json.loads, trace.read_text().splitlines()) if row["id"] == cuda["graph"])
    nodes = {row["id"]: row for row in graph["nodes"]}
    order = cuda["node_order"]
    require(recipes["mappings"][str(cuda["graph"])] == order, "Ordre CUDA différent")
    c1, c2 = {b: [] for b in range(1, 9)}, {b: [] for b in range(1, 9)}
    for staged, item in zip(cuda["nodes"], recipes["dispatches"], strict=True):
        node = nodes[staged["id"]]
        require(staged["op"] == item["op"] and staged["rows"] == item["rows"] and
                staged["block"] == item["model_block"] and staged["wave"] == item["wave"],
                f"Recette désynchronisée : {staged['id']}")
        op = item["op"]
        if op not in ("c1_relu", "c2_relu"):
            continue
        a, b = item["rows"]
        launch = {"grid": [30, 1 + (b - 1 - (a & ~3)) // 4, 1],
                  "block": [128, 1, 1], "shared_bytes": 29376}
        require(node["type"] == "kernel" and node["symbol"] == SYMBOL and node["query_error"] == 0 and
                node["launch"] == launch == item["launch"], f"Lancement différent : {node['id']}")
        record = {"node_id": node["id"], "wave": item["wave"], "rows": [a, b], "launch": launch,
                  "operands": item["onnx_operands"]}
        (c1 if op == "c1_relu" else c2)[item["model_block"]].append(record)
    for block, stages in c2.items():
        require(len(stages) == len(c1[block]) == 5 and [r["wave"] for r in stages] == list(range(5)),
                f"Fréquence C2 différente : {block}")
        require(stages[0]["rows"][0] == 0 and stages[-1]["rows"][1] == 540 and all(
            a["rows"][1] == b["rows"][0] for a, b in zip(stages, stages[1:])), "Bande C2 discontinue")
        require(all(a["node_id"] + 1 == b["node_id"] for a, b in zip(c1[block], stages, strict=True)),
                "C2 n'est pas le consommateur de C1")
        require(all(stage["operands"] == stages[0]["operands"] for stage in stages),
                "Les poids C2 changent au milieu du cadre")
    return c2


def weights(nodes, init, block, capture):
    node = nodes[f"/block_{block}/c2_r/eval_conv/Conv"]
    first = nodes[f"/block_{block}/act1/Relu"]
    final = nodes[f"/block_{block}/act1_1/Relu"]
    require(list(first.output) == [node.input[0]] and list(node.output) == list(final.input),
            f"Frontière C2 différente : {block}")
    w, b = (init[n] for n in node.input[1:])
    require(w.shape == (C, C, 3, 3) and b.shape == (C,), f"Forme différente C2 : {block}")
    wf, bf = capture / f"W_c2_{block}.raw", capture / f"B_c2_{block}.raw"
    require(np.array_equal(w, np.fromfile(wf, dtype="<f4").reshape(w.shape)) and
            np.array_equal(b, np.fromfile(bf, dtype="<f4")), f"Poids exportés différents : {block}")
    hashes = {"weights_f32_sha256": sha(wf), "bias_f32_sha256": sha(bf),
              "weights_onnx_sha256": hashlib.sha256(w.tobytes()).hexdigest(),
              "bias_onnx_sha256": hashlib.sha256(b.tobytes()).hexdigest()}
    return node.name, node.input[0], w, b, hashes


def t1_activations(model, names, rgb):
    view = promote(model)
    view.graph.ClearField("output")
    for tensor in names:
        view.graph.output.append(helper.make_tensor_value_info(tensor, onnx.TensorProto.FLOAT, [1, C, HEIGHT, WIDTH]))
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    session = ort.InferenceSession(view.SerializeToString(), opt, providers=["CPUExecutionProvider"])
    x, y = 436, 308
    picture = np.memmap(rgb, dtype="<f4", mode="r", shape=(1080, 1920, 3))
    crop = np.ascontiguousarray(picture[y:y + HEIGHT * 2, x:x + WIDTH * 2].transpose(2, 0, 1)[None])
    result = session.run(names, {session.get_inputs()[0].name: crop})
    return [np.ascontiguousarray(t[0].transpose(1, 2, 0), dtype="<f2") for t in result]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "cuda", "shader", "model", "capture", "bridge", "recipe", "trace", "out"):
        parser.add_argument(name, type=Path)
    p = parser.parse_args()
    require(sha(p.model) == SOURCE_SHA and sha(p.capture / "X.raw") == RGB_SHA,
            "Modèle ou image authentique différent")
    calls = kernel_calls(p.bridge, p.recipe, p.trace)
    model = onnx.load(p.model)
    nodes = {n.name: n for n in model.graph.node}
    init = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    layers = [weights(nodes, init, block, p.capture) for block in calls]
    inputs = t1_activations(model, [row[1] for row in layers], p.capture / "X.raw")
    cases = []
    for block, (layer, activation) in enumerate(zip(layers, inputs, strict=True), 1):
        node, tap, weight, bias, hashes = layer
        operands, = calls[block][0]["operands"]
        require(operands["node"] == node and operands["weights_sha256"] == hashes["weights_onnx_sha256"] and
                operands["bias_sha256"] == hashes["bias_onnx_sha256"], f"Poids de la recette différents : {block}")
        name = f"block-{block}"
        result = fixture(p.out, name, p.cpu, activation, weight, bias, (0, HEIGHT), None)
        packed = subprocess.check_output([p.cuda, p.out / name, "--verify-pack"], text=True).strip()
        require(packed == "mots_poids_cuda_exacts=24576", "Prévol pack CUDA différent")
        cases.append({"block": block, "node": node, "t1_cut": tap, **hashes, "cpu_comparison": result,
                      "checked_cuda_packed_words": 24576, "captured_launches": calls[block]})
    node, tap, weight, bias, hashes = layers[-1]
    result = fixture(p.out, "block-8-masked-band", p.cpu, inputs[-1], weight, bias, (3, 12), 0b1001)
    print(json.dumps({"capture": 3, "captured_c1_c2_symbols_identical": True, "symbol": SYMBOL,
                      "trace_sha256": sha(p.trace), "recipe_sha256": sha(p.recipe),
                      "shader_sha256": sha(p.shader), "model_sha256": SOURCE_SHA, "rgb_sha256": RGB_SHA,
                      "crop_xywh": [436, 308, WIDTH * 2, HEIGHT * 2],
                      "t1_source": "ORT CPU FP32 activations C1 après ReLU, converti en HWC FP16",
                      "cases": cases, "masked_band": result}, indent=2))


if __name__ == "__main__":
    main()
