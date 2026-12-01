#!/usr/bin/env python3
"""Inventaire des convolutions SPAN effectivement présentes dans les quatre modèles RC11."""

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from vertical_parity import (FLOAT16, FLOAT32, FRAME, FRAME_SHA, MODELS, UPGRADE, digest,
                             helper, metrics, np, numpy_helper, onnx, ort, pack_weights,
                             require, staged, TensorProto)


MODELS_SHA = {
    "V3.1_Balanced_SPANF3_b8f64": "b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c",
    "V3.1Sharp1_Balanced_SPANF3_b8f64": "dde763c8202cfebac5ec030ea6644f3ee339ea35bbda8a76e257405399552f0f",
    "V3.1_Performance_SPANF3_b5f48": "7b804d87320f37b7269d6e27796046fbd975e95e2aa1f65d5557f52a36282716",
    "V3.1Sharp1_Performance_SPANF3_b5f48": "72246eded3aab52f8d1a71613c0a1d900734b358d1820b62eb36f1ed376e1cf4",
}
CUDA_SOURCE = "src/gpu/cuda/backend/"
VK_SOURCE = "src/gpu/vulkan/"
NAMES = {"/conv_1/conv_1.1/eval_conv/Conv": "stem", "/conv_cat/Conv": "cat",
         "/to_pixel/eval_conv/Conv": "pixel"}
ROLE_CONTRACT = {
    "stem": {"cuda": "conv_kernel<S::kImage,M::kPlain>", "lowering": "dégroupage 2× depuis NCHW, halo zéro"},
    "c1": {"cuda": "conv_kernel<M::kPlain,true> | vertical::convolution", "lowering": "3×3 + biais/ReLU"},
    "c2": {"cuda": "conv_kernel<M::kPlain,true> | vertical::convolution", "lowering": "3×3 + biais/ReLU"},
    "c3": {"cuda": "conv_kernel<M::kGate> | vertical::convolution", "lowering": "3×3 fusionnée avec attention/skip dans CUDA"},
    "attention": {"cuda": "gate | vertical_gate", "lowering": "1×1 + biais/tanh et (v + skip) × contrôle"},
    "cat": {"cuda": "conv_kernel<Sources=4> | vertical::gate_cat | gate_cat_kernel", "lowering": "1×1 sur quatre sources ordonnées, alias S0 conditionnel"},
    "pixel": {"cuda": "conv_kernel<M::kPixel>", "lowering": "3×3, DepthToSpace 4× et écriture NCHW et/ou ring RGBA16"},
}
PATHS = {
    "cuda": ["span_native16.cu", "span_native_conv.cuh", "span_native16_kernels.cuh",
             "span_native_wino_vertical.cuh", "span_native_vertical_cat.cuh", "span_native_gate_cat.cuh"],
    "vulkan": ["shaders/net_conv_coopmat.glsl", "backend/net_lower_conv.cpp", "backend/net_weights.cpp"],
}


def signature(node, weights, bias, channels):
    cout, cin, kh, kw = weights.shape
    name = node.name
    if name in NAMES:
        role, block = NAMES[name], None
    else:
        match = re.fullmatch(r"/block_(\d+)/(?:((?:c[123]))_r/eval_conv|att_conv)/Conv", name)
        require(match is not None, f"convolution inconnue {name}")
        role, block = match.group(2) or "attention", int(match.group(1))
    expected = {
        "stem": (channels, 12, 3, 3), "pixel": (48, channels, 3, 3), "cat": (channels, 4 * channels, 1, 1),
        "attention": (channels, channels, 1, 1),
    }.get(role, (channels, channels, 3, 3))
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    require(weights.shape == expected and bias.shape == (cout,) and weights.dtype == bias.dtype == FLOAT16,
            f"forme/precision différente pour {name}")
    padding = kh // 2
    require(kh == kw and attrs == {"auto_pad": b"NOTSET", "group": 1, "pads": [padding] * 4,
                                   "kernel_shape": [kh, kw], "strides": [1, 1], "dilations": [1, 1]},
            f"attributs convolution différents pour {name}")
    return role, block, f"{cin}x{cout}x{kh}x{kw}", padding


def source_outputs(model, convolutions, crop, channels):
    nodes = list(model.graph.node)
    names = {node.input[0]: weights.shape[1] for node, weights, _ in convolutions}
    names.update({node.output[0]: weights.shape[0] for node, weights, _ in convolutions})
    outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, c, None, None]) for name, c in names.items()]
    prefix = nodes[:nodes.index(convolutions[-1][0]) + 1]
    used = {name for node in prefix for name in node.input}
    initializers = []
    for tensor in model.graph.initializer:
        if tensor.name not in used:
            continue
        data = numpy_helper.to_array(tensor)
        initializers.append(numpy_helper.from_array(data.astype(FLOAT32), tensor.name) if data.dtype == FLOAT16 else tensor)
    model_input = helper.make_tensor_value_info("input", TensorProto.FLOAT, list(crop.shape))
    graph = helper.make_graph(prefix, "span_all_conv_inputs_outputs", [model_input], outputs, initializers)
    probe = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(probe)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(probe.SerializeToString(), options, providers=["CPUExecutionProvider"])
    emitted = session.run(None, {"input": crop})
    require(all(t.ndim == 4 and t.shape[0] == 1 and t.shape[2:] == (9, 67) and np.isfinite(t).all()
                for t in emitted), f"préfixe CPU C{channels}")
    return {name: data[0].transpose(1, 2, 0) for name, data in zip(names, emitted, strict=True)}


def direct(x, weights, bias, pad):
    x = np.pad(x.astype(np.float64), ((pad, pad), (pad, pad), (0, 0)))
    kh, kw = weights.shape[2:]
    windows = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(0, 1))
    return np.einsum("xycrs,ocrs->xyo", windows, weights.astype(np.float64), optimize=True) + bias


def array_sha(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def cubecl_cpu(program, x, w, b, pad):
    h, width, cin = x.shape
    cout, _, k, _ = w.shape
    operands = x.astype(FLOAT16).astype(FLOAT32)
    shape = np.array([width, h, cin, cout, k], dtype="<u4")
    payload = b"".join(v.tobytes() for v in (shape, operands, w.astype(FLOAT32), b.astype(FLOAT32)))
    result = subprocess.run([program], input=payload, capture_output=True, timeout=10, check=True)
    output = np.frombuffer(result.stdout, dtype=FLOAT32).reshape(h, width, cout)
    reference = direct(operands, w, b, pad)
    error = metrics(output, reference)
    require(error["max"] <= 0.00015 * max(1.0, float(np.max(np.abs(reference)))), "divergence Rust/CubeCL CPU")
    return error


def routes(role, model_name, geometry, cubecl_checked, mlir):
    is_wino_relu = role in ("c1", "c2")
    cuda_direct = ROLE_CONTRACT[role]["cuda"]
    return {
        "neutral_recipe": {"status": "cpu_compared_each_node_to_onnxruntime", "entry": "direct OIHW + biais"},
        "glsl": {"stock_entry": "net_lower_conv.cpp → net_conv[_coopmat]", "stock_model_context":
                 "balanced_full_4x8_gpu" if model_name == "V3.1_Balanced_SPANF3_b8f64" else "pas de reçu 4x8 ici",
                 "new_port": "cpu_spirv_parity_each_node" if is_wino_relu else "non_tente_dans_ce_port",
                 "entry": "span_vertical_relu.comp" if is_wino_relu else ROLE_CONTRACT[role]["lowering"]},
        "slang": {"status": "direct_spirv_valide_par_signature", "entry": f"conv_direct.slang {geometry}",
                  "fused_cuda": "non_tente_dans_ce_port",
                  "precedent": "C64 SPAN C1 historique seulement" if role == "c1" else None},
        "mlir": {"status": "direct_spirv_valide_dans_corpus", "entry": f"Linalg Conv {geometry}, GPU MLIR NCHW",
                 "vulkan": mlir["module"], "proof": "mlir-corpus-cpu.json"},
        "syclomatic_adaptivecpp": {"status": "conversion_automatique_tentee_inexploitable", "entry": f"vrai RC11 {cuda_direct}",
                                   "contrat": "TU commune migrée partiellement, PTX et surface CUDA résiduels"},
        "cubecl": {"status": "corps_rust_cpu_verifie_par_noeud" if cubecl_checked else "non_tente_par_noeud",
                   "entry": "conv_cubecl.rs, spécialisation macro CubeCL non compilée",
                   "contrat": ROLE_CONTRACT[role]["lowering"]},
    }


def inspect(model_name, expected_sha, crop, cubecl, mlir_routes):
    channels, blocks = (64, 8) if "Balanced" in model_name else (48, 5)
    filename = f"2x_AnimeJaNai_HD_{model_name}_unshuffle_fp16.onnx"
    file = MODELS / filename
    require(digest(file) == expected_sha, model_name)
    model = onnx.load(file)
    positions = {node.name: index for index, node in enumerate(model.graph.node) if node.op_type == "Conv"}
    values = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    convolution = [(node, values[node.input[1]], values[node.input[2]]) for node in model.graph.node if node.op_type == "Conv"]
    require(len(convolution) == 4 * blocks + 3 and len({node.input[1] for node, _, _ in convolution}) == len(convolution),
            "comptage ou réutilisation des paramètres ONNX différent")
    producer = {output: node for node in model.graph.node for output in node.output}
    consumers = defaultdict(list)
    for node in model.graph.node:
        for value in node.input:
            consumers[value].append(node)
    captured = source_outputs(model, convolution, crop, channels)
    rows = []
    for node, w, b in convolution:
        role, block, geometry, pad = signature(node, w, b, channels)
        x = captured[node.input[0]]
        y = captured[node.output[0]]
        oracle = direct(x, w, b, pad)
        neutral = metrics(y, oracle)
        require(neutral["max"] <= 0.00015 * max(1.0, float(np.max(np.abs(oracle)))), f"divergence CPU {node.name}")
        preceding = producer[node.input[0]]
        following = consumers[node.output[0]]
        corpus_key = f"onnx/{filename}:graph/{positions[node.name]}"
        mlir = mlir_routes[corpus_key]
        weight_sha, bias_sha = array_sha(w), array_sha(b)
        require(mlir["uses_module"] and mlir["weights"] == weight_sha and mlir["bias"] == bias_sha,
                f"preuve MLIR étrangère à {node.name}")
        row = {"node": node.name, "role": role, "block": block, "signature": geometry, "padding": [pad] * 4,
               "corpus_key": corpus_key,
               "input": {"name": node.input[0], "producer": preceding.name, "operator": preceding.op_type,
                         "shape_nchw": [1, int(w.shape[1]), 540, 960]},
               "output": {"name": node.output[0], "shape_nchw": [1, int(w.shape[0]), 540, 960],
                          "consumers": {n.name: n.op_type for n in following}},
               "weights": {"name": node.input[1], "layout": "OIHW", "type": "FP16", "shape": list(w.shape),
                           "sha256": weight_sha},
               "bias": {"name": node.input[2], "type": "FP16 ONNX, promu FP32 CUDA", "sha256": bias_sha},
               "cuda": ROLE_CONTRACT[role] | {"accumulation_native16": ["acc16", "acc32"],
                                            "vertical_native16": role in ("c1", "c2", "c3"),
                                            "last_gate_cat_possible": block == blocks and role in ("c3", "attention") or role == "cat"},
               "neutral_cpu_vs_original_ort_fp32": neutral,
               "routes": routes(role, model_name, geometry, cubecl is not None, mlir)}
        if cubecl:
            row["cubecl_scalar_rust_cpu_vs_direct"] = cubecl_cpu(cubecl, x, w, b, pad)
        if role == "cat":
            require(preceding.op_type == "Concat", "source de cat différente")
            row["input"]["ordered_sources"] = list(preceding.input)
        if role == "pixel":
            depth = next(n for n in following if n.op_type == "DepthToSpace")
            attrs = {a.name: helper.get_attribute_value(a) for a in depth.attribute}
            require(attrs["blocksize"] == 4 and attrs["mode"] in (b"CRD", b"DCR"), "DepthToSpace différent")
            row["output"]["depth_to_space"] = {"block_size": 4, "mode": attrs["mode"].decode()}
        if role in ("c1", "c2"):
            require(len(following) == 1 and following[0].op_type == "Relu", "épilogue ReLU différent")
            h = x.astype(FLOAT16)
            packed = pack_weights(w)
            ref = np.maximum(direct(h, w, b, pad), 0)
            a32 = metrics(staged(h, packed, b, False), ref)
            a16 = metrics(staged(h, packed, b, True), ref)
            require(a32["max"] <= 0.009 * max(1.0, float(ref.max()))
                    and a16["max"] <= 0.02 * max(1.0, float(ref.max())), f"vertical CPU {node.name}")
            row["vertical_cpu_vs_direct"] = {"packed_sha256": array_sha(packed), "a32": a32, "a16": a16}
        rows.append(row)
    counts = Counter(row["role"] for row in rows)
    require(all(counts[r] == blocks for r in ("c1", "c2", "c3", "attention")) and
            all(counts[r] == 1 for r in ("stem", "cat", "pixel")), "couverture des rôles incomplète")
    return {"file": filename, "sha256": expected_sha, "channels": channels, "blocks": blocks, "counts": counts,
            "convolutions": rows}


def main(output, cubecl, mlir_receipt):
    checkout = UPGRADE / "rc115-stack-only-candidate"
    require(digest(FRAME) == FRAME_SHA, "empreinte du cadre")
    crop = np.memmap(FRAME, mode="r", shape=(1, 3, 1080, 1920), dtype=FLOAT16)[:, :, 320:338, 768:902].astype(FLOAT32)
    mlir_routes = json.loads(mlir_receipt.read_text())["routes"]
    models = {model: inspect(model, sha, crop, cubecl, mlir_routes) for model, sha in MODELS_SHA.items()}
    rows = [row for model in models.values() for row in model["convolutions"]]
    total = {
        "occurrences": len(rows), "weights_distinct_sha256": len({row["weights"]["sha256"] for row in rows}),
        "geometry_counts": Counter(row["signature"] for row in rows),
        "neutral_cpu_pass": len(rows), "vertical_cpu_pass": sum("vertical_cpu_vs_direct" in row for row in rows),
        "cubecl_scalar_rust_cpu_pass": sum("cubecl_scalar_rust_cpu_vs_direct" in row for row in rows),
    }
    require(total["occurrences"] == 116 and total["vertical_cpu_pass"] == 52, "couverture globale différente")
    paths = [CUDA_SOURCE + p for p in PATHS["cuda"]] + [VK_SOURCE + p for p in PATHS["vulkan"]]
    evidence = {path: digest(checkout / path) for path in paths}
    receipt = {"source_checkout": "fb6b1b58", "source_sha256": evidence, "frame_sha256": FRAME_SHA,
               "mlir_corpus_sha256": digest(mlir_receipt),
               "shape_1080p": {"work_w": 960, "work_h": 540}, "totals": total, "models": models}
    output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(total, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cubecl-cpu", type=Path)
    parser.add_argument("--mlir-receipt", type=Path, default=Path(__file__).with_name("mlir-corpus-cpu.json"))
    args = parser.parse_args()
    main(args.output, args.cubecl_cpu, args.mlir_receipt)
