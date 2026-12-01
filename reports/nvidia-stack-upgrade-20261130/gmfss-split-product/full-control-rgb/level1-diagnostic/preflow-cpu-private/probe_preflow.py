#!/usr/bin/env python3
"""Coupes CPU et interventions à entrées communes du préflot mixte GMFlow."""
import argparse
from collections import Counter, deque
import os
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "prefix-chain-private")]
import prefix_chain as pc
from probe_level1 import oracle

p, tail = pc.p, pc.tail
COARSE_LOW = "__m3_precision__1106"
COARSE = "__m3_precision__1111"
RESIDUAL = "__m3_precision__2029"
FINE = "__m3_precision__2030"
KEY = "__m3_precision__1766"
SCORE = "__m3_precision__2026"
SCALE = "__m3_precision__2023"
PROB = "__m3_precision__2027"
POS = "/flownet/Add_11_output_0"
QUERY = "/flownet/Cast_52_output_0"
EXPECTATION = "/flownet/MatMul_2_output_0"
PROP_PROB = "__m3_precision__2059"
WARP_INPUT = "/flownet/Cast_28_output_0"
WARP_GRID = "/flownet/Concat_37_output_0"
WARP_OUTPUT = "/flownet/GridSample_output_0"
F32 = TensorProto.FLOAT
FLOW_SHAPE = tail.FLOW_SHAPE
B, _, H, W = FLOW_SHAPE
SHAPES = {**pc.OUTPUTS, COARSE_LOW: (B, 2, H // 2, W // 2), COARSE: FLOW_SHAPE,
          RESIDUAL: FLOW_SHAPE, FINE: FLOW_SHAPE, KEY: tail.FEATURE_SHAPE,
          SCORE: (B, H * W, 81), SCALE: (), PROB: (B, H * W, 81), POS: (B, H * W, 81, 2),
          QUERY: FLOW_SHAPE, EXPECTATION: (B, H * W, 1, 2), PROP_PROB: (B * H * W, 1, 9),
          WARP_INPUT: tail.FEATURE_SHAPE, WARP_GRID: (B, H, W, 2), WARP_OUTPUT: tail.FEATURE_SHAPE}
ORACLE_TAPS = (("/flownet/feature_flow_attn/Transpose_3_output_0", COARSE_LOW),
               ("/flownet/Mul_16_output_0", COARSE), ("/flownet/Cast_60_output_0", RESIDUAL),
               ("/flownet/Add_28_output_0", FINE))


def attributes(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def contract(model):
    graph = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True).graph
    types = {v.name: v.type.tensor_type.elem_type for v in [*graph.input, *graph.output, *graph.value_info]}
    p.check(all(types[v] == F32 for v in SHAPES), "types FP32 aux frontières")
    nodes = {n.name: n for n in graph.node}
    add, resize, mul = (nodes[f"/flownet/{name}"] for name in ("Add_28", "Resize", "Mul_16"))
    p.check(list(add.input) == [COARSE, RESIDUAL] and list(add.output) == [FINE] and add.op_type == "Add",
            "contrat Add_28")
    p.check(resize.op_type == "Resize" and resize.input[0] == COARSE_LOW and
            attributes(resize)["coordinate_transformation_mode"] == b"align_corners" and
            attributes(resize)["mode"] == b"linear" and not resize.input[1] and
            resize.output[0] == mul.input[0] and mul.output[0] == COARSE, "contrat Resize")
    producers = {v: n for n in graph.node for v in n.output}
    def constant(value):
        return numpy_helper.to_array(attributes(producers[value])["value"]).tolist()

    p.check(constant(resize.input[2]) == [1., 1., 2., 2.] and constant(mul.input[1]) == 2.,
            "facteurs Resize ×2")
    names = ("Div_31", "Where", "Softmax_1", "MatMul_2", "Sub_7", "Cast_60", "Add_28",
             "feature_flow_attn_1/MatMul", "feature_flow_attn_1/Softmax", "feature_flow_attn_1/MatMul_1")
    ops = {name: nodes[f"/flownet/{name}"] for name in names}
    p.check(all(types[n.output[0]] == F32 for n in ops.values()), "types FP32 des opérations locales")
    reductions = [n for n in graph.node if n.name == "/flownet/ReduceSum" or
                  n.name.startswith("/flownet/ReduceSum_")]
    p.check(len(reductions) == 81 and all(types[n.output[0]] == F32 and
            producers[n.input[0]].op_type == "Mul" and types[n.input[0]] == F32
            for n in reductions), "les 81 produits/réductions restent FP32")
    p.check(ops["Div_31"].input[1] == SCALE, "diviseur local")
    sentinel = constant(ops["Where"].input[1])
    p.check(sentinel == -10000 and attributes(ops["Softmax_1"]) == {"axis": -1} and
            list(ops["Where"].output) == [SCORE] and list(ops["Softmax_1"].output) == [PROB] and
            list(ops["MatMul_2"].output) == [EXPECTATION] and ops["MatMul_2"].input[1] == POS and
            ops["Sub_7"].input[1] == QUERY, "contrat résidu local")

    consumers = {}
    for node in graph.node:
        if node.op_type not in ("Shape", "Size"):
            for name in node.input:
                consumers.setdefault(name, []).append(node)
    todo, seen = deque([(COARSE, ())]), set()
    path = None
    while todo:
        value, steps = todo.popleft()
        if value == RESIDUAL:
            path = steps
            break
        if value not in seen:
            seen.add(value)
            for node in consumers.get(value, ()):
                todo.extend((v, (*steps, node.name)) for v in node.output)
    p.check(path is not None and "/flownet/GridSample" in path and
            "/flownet/Softmax_1" in path, "dépendance coarse vers résidu par warp")
    warp = nodes["/flownet/GridSample"]
    p.check(warp.op_type == "GridSample" and list(warp.input) == [WARP_INPUT, WARP_GRID] and
            list(warp.output) == [WARP_OUTPUT] and
            attributes(warp) == {"align_corners": 1, "mode": b"bilinear", "padding_mode": b"zeros"},
            "contrat warp coarse")
    return {"types": {key: "float32" for key in ops}, "f32_local_dot_count": len(reductions),
            "coarse_to_residual": path, "mask_sentinel": sentinel}


def cut(model, sources, outputs):
    """Garde la fermeture de dépendances jusqu'aux seules entrées injectées."""
    graph = model.graph
    available = {"", *sources}
    producers = {v: idx for idx, n in enumerate(graph.node) for v in n.output if v}
    initializers = {v.name for v in graph.initializer}
    indexes, used_inputs, used_weights, todo = set(), set(), set(), list(outputs)
    while todo:
        name = todo.pop()
        if name in available:
            if name in sources:
                used_inputs.add(name)
            continue
        available.add(name)
        if name in initializers:
            used_weights.add(name)
            continue
        p.check(name in producers, "entrée manquante pour la coupe : " + name)
        index = producers[name]
        if index not in indexes:
            indexes.add(index)
            todo.extend(graph.node[index].input)
    inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT16 if name == pc.INPUT else F32,
                                           pc.INPUT_SHAPE if name == pc.INPUT else SHAPES[name])
              for name in sources if name in used_inputs]
    nodes = [graph.node[i] for i in sorted(indexes)]
    weights = [v for v in graph.initializer if v.name in used_weights]
    declarations = [helper.make_tensor_value_info(name, F32, SHAPES[name]) for name in outputs]
    result = onnx.ModelProto()
    result.CopyFrom(model)
    result.graph.CopyFrom(helper.make_graph(nodes, "gmflow-cpu-intervention", inputs, declarations,
                                           initializer=weights))
    onnx.checker.check_model(result, full_check=True)
    return p.mask.session(result.SerializeToString()), {"inputs": [v.name for v in inputs], "nodes": len(nodes),
                                                        "ops": dict(Counter(n.op_type for n in nodes))}


def run(session, outputs, feed):
    result = dict(zip(outputs, session.run(list(outputs), {v.name: feed[v.name] for v in session.get_inputs()}),
                      strict=True))
    for name, val in result.items():
        p.check(val.shape == SHAPES[name] and val.dtype == np.float32 and np.isfinite(val).all(), name)
    return result


def same(actual, expected, message):
    p.check(p.mask.arr_sha(actual) == p.mask.arr_sha(expected), message)


def resize64(low):
    def axis(before, after):
        pos = np.arange(after, dtype=np.float64) * (before - 1) / (after - 1)
        lo = np.floor(pos).astype(np.intp)
        return lo, np.minimum(lo + 1, before - 1), pos - lo

    y0, y1, wy = axis(low.shape[-2], H)
    x0, x1, wx = axis(low.shape[-1], W)
    low = low.astype(np.float64)
    x = low[..., x0] * (1 - wx) + low[..., x1] * wx
    return (2 * (x[..., y0, :] * (1 - wy[:, None]) + x[..., y1, :] * wy[:, None])).astype(np.float32)


def warp64(source, grid):
    source = source.astype(np.float64)
    x = (1 + grid[..., 0].astype(np.float64)) * ((W - 1) / 2)
    y = (1 + grid[..., 1].astype(np.float64)) * ((H - 1) / 2)
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    wx, wy = x - x0, y - y0
    result = np.zeros_like(source)
    for batch in range(B):
        for dy, weight_y in ((0, 1 - wy), (1, wy)):
            for dx, weight_x in ((0, 1 - wx), (1, wx)):
                ix, iy = x0[batch] + dx, y0[batch] + dy
                valid = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
                sample = source[batch][:, iy.clip(0, H - 1), ix.clip(0, W - 1)]
                result[batch] += sample * np.where(valid, weight_x[batch] * weight_y[batch], 0)
    return result.astype(np.float32)


def local_score64(base, contract_info):
    qxy = base[QUERY].transpose(0, 2, 3, 1).reshape(B, H * W, 1, 2).astype(np.intp)
    coords = base[POS].astype(np.intp)
    p.check(np.array_equal(coords, base[POS]) and np.array_equal(qxy[..., 0, :],
            np.broadcast_to(np.stack(np.meshgrid(np.arange(W), np.arange(H)), axis=-1).reshape(1, H * W, 2),
                            (B, H * W, 2))), "grille locale x/y")
    offsets = coords[0, 0].tolist()
    p.check(sorted(map(tuple, offsets)) == [(x, y) for x in range(-4, 5) for y in range(-4, 5)] and
            np.array_equal(coords - qxy, np.broadcast_to(offsets, coords.shape)), "81 offsets entiers")
    key = np.pad(base[KEY].astype(np.float64), ((0, 0), (0, 0), (4, 4), (4, 4)))
    query = base[pc.FEATURE].astype(np.float64)
    score = np.empty_like(base[SCORE], dtype=np.float64)
    for index, (dx, dy) in enumerate(offsets):
        patch = key[..., 4 + dy:4 + dy + H, 4 + dx:4 + dx + W]
        score[..., index] = np.einsum("bchw,bchw->bhw", query, patch, optimize=False).reshape(B, H * W)
    score /= float(base[SCALE])
    x, y = coords[..., 0], coords[..., 1]
    mask = (x < 0) | (x >= W) | (y < 0) | (y >= H)
    p.check(np.array_equal(mask, base[SCORE] == contract_info["mask_sentinel"]), "masque des offsets")
    score[mask] = contract_info["mask_sentinel"]
    p.check(np.max(np.abs(score - base[SCORE])) < 1e-4, "géométrie du score indépendante")
    return score, (coords - qxy).astype(np.float64)


def softmax64(logits):
    exp = np.exp(logits.astype(np.float64) - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def nchw(v):
    return v.reshape(B, H, W, 2).transpose(0, 3, 1, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    p.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not args.out.exists(), "GPU masqué et sortie neuve")
    receipt = pc.check_preflight()
    model = onnx.load(pc.PREPARED / "prefix.onnx")
    contract_info = contract(model)
    frames = np.fromfile(receipt["translation_input"], "<f2").reshape(pc.INPUT_SHAPE)
    p.check(np.isfinite(frames).all() and p.mask.arr_sha(frames) == receipt["translation_sha256"],
            "octets de la mire translation")
    taps, taps_contract = cut(model, (pc.INPUT,), tuple(SHAPES))
    base = run(taps, tuple(SHAPES), {pc.INPUT: frames})
    p.check(base[SCALE] == np.float32(np.sqrt(tail.FEATURE_SHAPE[1])), "échelle du score local")
    del taps
    for name, file in zip(pc.OUTPUTS, ["flow.f32", "feature.f32"], strict=True):
        same(base[name], pc.load(name, tail.FIXTURE / file), "préfixe CPU/oracle : " + name)

    _, _, _, _, oracle_values = oracle(tuple((name, SHAPES[tap]) for name, tap in ORACLE_TAPS))
    for (_, tap), value in zip(ORACLE_TAPS, oracle_values, strict=True):
        same(base[tap], value, "oracle indépendant : " + tap)
    same(base[COARSE] + base[RESIDUAL], base[FINE], "C+R float32")
    same(nchw(base[EXPECTATION]) - base[QUERY], base[RESIDUAL], "soustraction float32")

    prop, prop_contract = cut(model, (FINE, PROP_PROB, pc.FEATURE), (pc.FLOW,))
    coupled_outputs = (pc.FLOW, pc.FEATURE, RESIDUAL, FINE, PROP_PROB)
    coupled, coupled_contract = cut(model, (pc.INPUT, COARSE), coupled_outputs)
    fixed = run(coupled, coupled_outputs, {pc.INPUT: frames, COARSE: base[COARSE]})
    for name in coupled_outputs:
        same(fixed[name], base[name], "coupe coarse sans intervention : " + name)
    same(run(prop, (pc.FLOW,), base)[pc.FLOW], base[pc.FLOW], "coupe propagation sans intervention")

    cnn = p.mask.session(str(tail.FIXTURE / "cnn.onnx"))
    apply, _ = tail.make_cut()
    baseline = p.load(tail.BASE)
    truth = np.fromfile(tail.FIXTURE / "masks.u8", "u1").reshape(2, 576, 960)
    reference = {name: pc.rgb.load_array(tail.FIXTURE / f"flow{i}-oracle.f32", "<f4", p.m3.OUTPUTS[role])
                 for i, (name, role) in enumerate(zip(tail.OUTS, tail.ROLES, strict=True))}

    def quality(flow, feature):
        logits, = cnn.run([tail.LOGITS_CNN], {pc.FLOW: flow, pc.FEATURE: feature})
        pair = dict(zip(tail.OUTS, apply.run(list(tail.OUTS), {pc.FLOW: flow, tail.LOGITS: logits}), strict=True))
        return tail.quality(pair, reference, truth, baseline)

    whole, original = pc.rgb.checked_capture()
    whole_pair = dict(zip(tail.OUTS, (original[role] for role in tail.ROLES), strict=True))
    controls = {"cpu": quality(base[pc.FLOW], base[pc.FEATURE]),
                "archived_whole_trt": tail.quality(whole_pair, reference, truth, baseline)}
    p.check(controls["cpu"]["exact_flows"] and controls["cpu"]["mask_flips"] == [0, 0] and
            not controls["archived_whole_trt"]["isolated_subset_eligible"], "contrôles positif et négatif")
    del original, whole_pair

    score64, offsets = local_score64(base, contract_info)
    prob64 = softmax64(base[SCORE])
    full_local_prob64 = softmax64(score64)
    coarse64 = resize64(base[COARSE_LOW])
    coupled_changed = run(coupled, coupled_outputs, {pc.INPUT: frames, COARSE: coarse64})
    del coupled
    warp, warp_contract = cut(model, (pc.INPUT, COARSE, WARP_OUTPUT), coupled_outputs)
    warp_feed = {pc.INPUT: frames, COARSE: base[COARSE], WARP_OUTPUT: base[WARP_OUTPUT]}
    fixed_warp = run(warp, coupled_outputs, warp_feed)
    for name in coupled_outputs:
        same(fixed_warp[name], base[name], "coupe warp sans intervention : " + name)
    warp64_value = warp64(base[WARP_INPUT], base[WARP_GRID])
    warp_changed = run(warp, coupled_outputs, {**warp_feed, WARP_OUTPUT: warp64_value})
    del warp
    exact_float_probs = base[PROB].astype(np.float64)
    rounded_absolute = np.einsum("bpj,bpjc->bpc", exact_float_probs, base[POS], optimize=False)
    grid64 = base[QUERY].astype(np.float64)
    # La somme d'une ligne de probabilités FP32 peut s'écarter de 1. L'expression
    # compensée garde l'espérance absolue pour peser cette erreur séparément.
    residual_abs64 = (nchw(rounded_absolute) - grid64).astype(np.float32)
    residual_centered64 = nchw(np.einsum("bpj,bpjc->bpc", exact_float_probs, offsets)).astype(np.float32)
    residual_sm64 = nchw(np.einsum("bpj,bpjc->bpc", prob64, offsets)).astype(np.float32)
    residual_corr64 = nchw(np.einsum("bpj,bpjc->bpc", full_local_prob64, offsets)).astype(np.float32)

    def evaluate(flow, feature, fine):
        return {"preflow_delta": pc.difference(flow, base[pc.FLOW]),
                "feature_delta": pc.difference(feature, base[pc.FEATURE]),
                "fine_delta": pc.difference(fine, base[FINE]), "quality": quality(flow, feature)}

    arms = {"resize64_coupled": evaluate(coupled_changed[pc.FLOW], coupled_changed[pc.FEATURE],
                                         coupled_changed[FINE]),
            "warp64_coupled_same_grid": evaluate(warp_changed[pc.FLOW], warp_changed[pc.FEATURE],
                                                 warp_changed[FINE])}
    for name, result in (("resize64_coupled", coupled_changed), ("warp64_coupled_same_grid", warp_changed)):
        arms[name]["residual_delta"] = pc.difference(result[RESIDUAL], base[RESIDUAL])
    for name, c, r in (
        ("resize64_add_only", coarse64, base[RESIDUAL]),
        ("residual_absolute64", base[COARSE], residual_abs64),
        ("residual_centered64", base[COARSE], residual_centered64),
        ("residual_softmax64_centered", base[COARSE], residual_sm64),
        ("residual_score64_softmax64_centered", base[COARSE], residual_corr64),
    ):
        fine = c + r
        flow = run(prop, (pc.FLOW,), {**base, FINE: fine})[pc.FLOW]
        arms[name] = evaluate(flow, base[pc.FEATURE], fine)
        arms[name]["residual_delta"] = pc.difference(r, base[RESIDUAL])

    p.dump(args.out, {
        "scope": "Mire translation seule, substitutions CPU à entrées communes, aucun tap du TensorRT entier.",
        "onnxruntime": ort.__version__, "provider": "CPUExecutionProvider", "gpu": False,
        "source_sha256": receipt["source_sha256"], "prefix_sha256": receipt["prefix_sha256"],
        "translation_sha256": receipt["translation_sha256"], "stock_oracle_sha256": p.sha(p.mask.SOURCE),
        "gate_mask_flips": pc.rgb.gpu.MAX_MASK_FLIPS, "archived_whole_plan_sha256": whole["plan_sha"],
        "tap_hashes": {name: p.mask.arr_sha(value) for name, value in base.items()},
        "contract": contract_info, "cuts": {"taps": taps_contract, "propagation": prop_contract,
                                            "coupled_coarse": coupled_contract, "coupled_warp": warp_contract},
        "controls": controls, "coarse_resize_delta": pc.difference(coarse64, base[COARSE]),
        "warp_same_grid_delta": pc.difference(warp64_value, base[WARP_OUTPUT]),
        "local_score_delta": pc.difference(score64, base[SCORE]),
        "softmax_delta": pc.difference(prob64, base[PROB]),
        "probability_row_sum_max_delta": float(np.max(np.abs(exact_float_probs.sum(axis=-1) - 1))),
        "arms": arms,
    })
    for name, arm in arms.items():
        print(name, arm["quality"]["mask_flips"], "preflow max", arm["preflow_delta"]["max_abs"])


if __name__ == "__main__":
    main()
