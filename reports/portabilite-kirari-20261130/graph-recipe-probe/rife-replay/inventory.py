#!/usr/bin/env python3
"""Vérifie les blocs RIFE des captures RC115 et les six programmes Vulkan B2 réels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
UPGRADE = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
CAPTURES = ROOT / "build/chantier-nvidia/graph-recipe-probe/production-v2"
PRODUCTION_MODELS = CAPTURES / "profile/profil/.cache/kirari/modeles"
PORTABLE_MODELS = UPGRADE / "rife-motion-b2-stage-v1/models"
PRIVATE = HERE.parents[1] / "rife-fused-diagnostic/wide-private/motion-b2-private"
MANIFEST = "rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-motion.rifefused"

# Demi-intervalles dans l'ordre topologique. Un bloc réunit les tactiques et le
# poids ONNX correspondant, y compris les opérateurs que TensorRT a fondus.
TAIL_TRT = (
    ("entry", 1), ("B0", 11), ("glue1", 1), ("B1", 11), ("glue2", 1), ("B2", 21),
    ("glue3", 1), ("B3", 20), ("glue4", 1), ("B4", 20), ("finish", 1),
)
TAIL_HYBRID = (
    ("entry", 1), ("B0", 11), ("glue1", 1), ("B1", 11), ("glue2", 1), ("B2", 21),
    ("glue3+B3", 11), ("glue4+B4+finish", 11),
)
CASES = {
    0: ("trt", "Both", 9),
    1: ("trt", "Both", 9),
    2: ("hybrid", "Both", 4),
    4: ("hybrid", "None", 4),
    5: ("hybrid", "Second", 4),
    6: ("hybrid", "Second", 4),
}
PREFIXES = {"trt": TAIL_TRT, "hybrid": TAIL_HYBRID}
CAST_AND_ENCODER = {
    "Both": ("cast", "E(A)", "E(B)"),
    "Second": ("cast", "shift(B→A)", "E(B)"),
    "None": (),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def array_sha(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def shape(info):
    tensor = info.type.tensor_type
    return (onnx.TensorProto.DataType.Name(tensor.elem_type),
            [dim.dim_value for dim in tensor.shape.dim])


def model_inventory(production, candidate):
    original = onnx.shape_inference.infer_shapes(onnx.load(production), check_type=True, strict_mode=True)
    portable = onnx.shape_inference.infer_shapes(onnx.load(candidate), check_type=True, strict_mode=True)
    original_nodes = [(n.name, n.op_type, list(n.input), list(n.output)) for n in original.graph.node]
    portable_nodes = [(n.name, n.op_type, list(n.input), list(n.output)) for n in portable.graph.node]
    require(original_nodes == portable_nodes, str(production))
    original_values = {item.name: numpy_helper.to_array(item) for item in original.graph.initializer}
    portable_values = {item.name: numpy_helper.to_array(item) for item in portable.graph.initializer}
    require(original_values.keys() == portable_values.keys(), str(production))
    promoted = 0
    values = {}
    for name, value in original_values.items():
        revised = portable_values[name]
        expected = value.astype(np.float32) if revised.dtype != value.dtype else value
        require(expected.dtype == revised.dtype and expected.shape == revised.shape and
                array_sha(expected) == array_sha(revised), f"{production}: {name}")
        promoted += value.size if expected.dtype != value.dtype else 0
        values[name] = {"shape": value.shape, "source_type": str(value.dtype),
                        "source_sha256": array_sha(value), "replay_type": str(revised.dtype),
                        "replay_sha256": array_sha(revised)}
    require([shape(x)[1] for x in (*original.graph.input, *original.graph.output)] ==
            [shape(x)[1] for x in (*portable.graph.input, *portable.graph.output)], f"formes {production}")
    convolutions = []
    for node in original.graph.node:
        if node.op_type not in {"Conv", "ConvTranspose"}:
            continue
        require(all(name in values for name in node.input[1:]), node.name)
        convolutions.append({"name": node.name, "op": node.op_type, "input": node.input[0],
                             "output": node.output[0], "initializers": list(node.input[1:])})
    return {"source_io": [shape(x) for x in (*original.graph.input, *original.graph.output)],
            "replay_io": [shape(x) for x in (*portable.graph.input, *portable.graph.output)],
            "promoted_values": int(promoted), "nodes": dict(Counter(n.op_type for n in original.graph.node)),
            "convolutions": convolutions, "initializers": values}


def pieces(artifact_reader):
    b2_stage = json.loads((PRIVATE / "stage-build-v1.json").read_text())
    b2_reader = json.loads((PRIVATE / "reader-private/prepare-v2.json").read_text())
    cache_dir = UPGRADE / "rife-motion-b2-reader-v1/profile/profil/.cache/kirari/engines/vulkan"
    production = PRODUCTION_MODELS / MANIFEST
    candidate = PORTABLE_MODELS / MANIFEST
    require(sha(production) == sha(candidate) == b2_stage["models_sha256"][MANIFEST], MANIFEST)
    lines = production.read_text().splitlines()
    require(lines[:4] == ["kirari-rife-fused 1", "output motion", "size 1088 1920",
                          "reduce 8 8 4 2 1"], MANIFEST)
    names = [line.split()[1] for line in lines if line.startswith("piece ")]
    digests = next(line.split()[1:] for line in lines if line.startswith("digests "))
    blocks = {}
    for index, name in enumerate(names):
        source = PRODUCTION_MODELS / name
        replay = PORTABLE_MODELS / (name.replace(".onnx", ".fp32.onnx") if index < 4 else name)
        require(sha(source) == digests[index] == b2_stage["models_sha256"][name], name)
        require(sha(replay) == b2_stage["models_sha256"][replay.name], replay.name)
        artifacts = list(cache_dir.glob(f"{replay.stem}-*.ajpvk"))
        require(len(artifacts) == 1, replay.stem)
        artifact = artifacts[0]
        if isinstance(b2_reader["cache_initial"][artifact.name], dict):
            require(sha(artifact) == b2_reader["cache_initial"][artifact.name]["sha256"], artifact.name)
        output = subprocess.run([artifact_reader, artifact], check=True, text=True, capture_output=True)
        model_sha, *dispatches = output.stdout.splitlines()
        require(model_sha == sha(replay), f"digest modèle dans {artifact.name}")
        lowered = []
        for dispatch in dispatches:
            node_id, node, shader, gx, gy, gz, subgroup, bindings = shlex.split(dispatch)
            lowered.append({"node_id": int(node_id), "node": node, "shader": shader,
                            "groups": [int(gx), int(gy), int(gz)], "subgroup": int(subgroup),
                            "bindings": int(bindings)})
        blocks["E" if index == 0 else f"B{index - 1}"] = {
            "source": source.name, "source_sha256": sha(source), "replay": replay.name,
            "replay_sha256": sha(replay), "artifact": artifact.name, "artifact_sha256": sha(artifact),
            "dispatches": lowered, **model_inventory(source, replay),
        }
    require(list(blocks) == ["E", "B0", "B1", "B2", "B3", "B4"], "six morceaux")
    return sha(production), blocks


def category(name):
    for marker in ("fused_entry", "fused_glue", "fused_finish", "compact_encoder_kernel",
                   "glue_conv_kernel", "glue_staged", "resident_residual_kernel", "finish_conv_kernel"):
        if f"::{marker}" in name:
            return marker
    if "rife_native::conv_kernel<" in name:
        return "native_conv"
    if "permutationKernelPLC3" in name or "cuInt8::nhwcTonchw<" in name:
        return "reformat"
    if "_deconv_" in name:
        return "deconv"
    if "_fprop_" in name:
        return "conv"
    if name.startswith(("generatedNativePointwise", "__myl_")):
        return "pointwise"
    raise ValueError(f"Symbole inconnu {name}")


TARGET = {
    "E.trt": ["reformat", "conv", "pointwise", "conv", "pointwise",
              "conv", "pointwise", "deconv", "reformat"],
    "E.hybrid": ["compact_encoder_kernel", "native_conv", "native_conv", "compact_encoder_kernel"],
    "entry": ["fused_entry"],
    "B0": ["conv"] * 10 + ["deconv"],
    "B1": ["conv"] * 10 + ["deconv"],
    "B2": ["conv", "pointwise"] * 10 + ["deconv"],
    "B3": ["conv"] + ["conv", "pointwise"] * 9 + ["deconv"],
    "B4": ["conv"] + ["conv", "pointwise"] * 9 + ["deconv"],
    "glue3+B3": ["glue_conv_kernel"] + ["native_conv"] * 10,
    "glue4+B4+finish": ["glue_staged", "native_conv"] + ["resident_residual_kernel"] * 8 + ["finish_conv_kernel"],
    "finish": ["fused_finish"],
    **{f"glue{k}": ["fused_glue"] for k in range(1, 5)},
}


def classify(trace, receipt):
    raw = trace.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == receipt["trace_sha256"], "SHA de la capture")
    require(sha(trace.parent / "kirari_backend_tensorrt.so") == receipt["module_sha256"], "module CUDA")
    witnessed = {row["id"]: row for row in receipt["rows"] if "::FusedGraphs::instantiate(" in row["caller"]}
    require(set(witnessed) == set(CASES), "identifiants des six captures RIFE")
    graphs = {}
    captures = {graph["id"]: graph for graph in map(json.loads, raw.splitlines())}
    unique = list(dict.fromkeys(node["symbol"] for case in CASES for node in captures[case]["nodes"]))
    result = subprocess.run(["c++filt"], input="\n".join(unique), capture_output=True, text=True, check=True)
    symbols = dict(zip(unique, result.stdout.splitlines(), strict=True))
    for case, (route, encode, length) in CASES.items():
        capture, observed = captures[case], witnessed[case]
        order = observed["topological_order"]
        end = len(capture["nodes"])
        require(observed["known_symbols"] == observed["nodes"] == end and observed["linear"], str(case))
        require(sorted(order) == list(range(end)), f"nœuds {case}")
        nodes = {node["id"]: node for node in capture["nodes"]}
        require(sorted(tuple(edge) for edge in capture["edges"]) ==
                sorted((a, b, 0, 0, 0) for a, b in zip(order, order[1:])), f"arêtes {case}")
        launches = [{"id": node["id"], "symbol": symbols[node["symbol"]], **node["launch"]}
                    for node in (nodes[n] for n in order) if node["type"] == "kernel"]
        require(len(launches) == end, f"type {case}")
        selected = {"Both": ["E(A)", "E(B)"], "Second": ["E(B)"], "None": []}[encode]
        expected = tuple((name, length) for name in selected) + PREFIXES[route]
        ranges, start = [], 0
        for name, count in expected:
            sop = TARGET[f"E.{route}" if name.startswith("E(") else name]
            matched = launches[start:start + count]
            require([category(n["symbol"]) for n in matched] == sop, f"capture {case}: {name}")
            if name == "entry" or name in {"glue1", "glue2", "glue3", "glue4"}:
                layout = "true" if route == "hybrid" else "false"
                template = f"<{layout}>" if name == "entry" else f", {name[-1]}, {layout}>"
                require(template in matched[0]["symbol"], f"layout {case}: {name}")
            ranges.append({"stage": name, "begin": start, "end": start + count})
            start += count
        require(start == end, f"couverture {case}")
        graphs[case] = {"route": route, "encode": encode, "first_block": 0,
                        "ranges": ranges, "launches": launches}
    for ref, case, skip in ((0, 1, 0), (2, 4, 8), (2, 5, 4), (5, 6, 0)):
        a, b = graphs[ref]["launches"][skip:], graphs[case]["launches"]
        strip_id = lambda launch: {k: v for k, v in launch.items() if k != "id"}
        require(list(map(strip_id, a)) == list(map(strip_id, b)), f"lancements {ref}/{case}")
    return graphs


def portable_variants(blocks):
    variants = []
    for encode, prefix in CAST_AND_ENCODER.items():
        for first in (0, 2):
            stages = (*prefix, *(stage for block in range(first, 5)
                                  for stage in ("entry" if block == 0 else f"glue{block}", f"B{block}")), "finish")
            dispatches = sum(len(blocks[stage.split("(")[0]]["dispatches"])
                             if stage[0] in "EB" else 0 if stage.startswith("shift") else 1
                             for stage in stages)
            variants.append({"encode": encode, "first_block": first, "stages": stages,
                             "dispatches": dispatches, "copies": int(encode == "Second"),
                             "capture_ids": [index for index, (_, mode, _) in CASES.items()
                                             if mode == encode and first == 0]})
    return variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-reader", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads((CAPTURES / "receipt.json").read_text())
    models_sha, programs = pieces(args.artifact_reader)
    graphs = classify(CAPTURES / "captures.ndjson", receipt)
    result = {
        "scope": "RIFE 4.25 motion, H1088 W1920, inventaire CPU, aucune exécution GPU",
        "capture_sha256": receipt["trace_sha256"], "cuda_module_sha256": receipt["module_sha256"],
        "split_manifest_sha256": models_sha,
        "portable_module_sha256": json.loads((PRIVATE / "engine-private/build-v1.json").read_text())["module"]["sha256"],
        "onnx_and_vulkan": programs, "cuda_captures": graphs, "vulkan_variants": portable_variants(programs),
        "production_precisions": {"E": "native f32", "B0": "TensorRT FP16", "B1": "TensorRT FP16",
                                  "B2": "TensorRT FP16", "B3": "native mixte, tête f32", "B4": "native f16"},
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(graphs)} captures, {sum(len(g['launches']) for g in graphs.values())} noyaux CUDA")
    print("Dispatchs Vulkan observés dans les artefacts:", ", ".join(f"{p}={len(v['dispatches'])}"
                                                                     for p, v in programs.items()))


if __name__ == "__main__":
    main()
