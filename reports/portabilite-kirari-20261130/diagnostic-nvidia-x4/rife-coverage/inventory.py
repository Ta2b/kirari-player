#!/usr/bin/env python3
"""Vérifie les 502 nœuds CUDA et résume les plages pertinentes pour le portage."""

import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[4]
ARCHIVE = ROOT / "build/chantier-nvidia/graph-recipe-probe/production-v2"
LOGICAL = ROOT / ("reports/portabilite-kirari-20261130/graph-recipe-probe/rife-replay/"
                  "rife-425-replay-v1.json")
SOURCE = ROOT / "src/gpu/cuda/backend"
FROZEN = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130/src/src/gpu/cuda/backend"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def short_kernel(symbol):
    if "CUTENSOR_NAMESPACE" in symbol:
        return "cuTENSOR : permutation/conversion"
    if "implicit_gemm" in symbol:
        return "TensorRT : convolution GEMM implicite"
    if symbol.startswith("void kirari::gpu::cuda::"):
        return (symbol.removeprefix("void kirari::gpu::cuda::").replace("(anonymous namespace)::", "")
                .split("<", 1)[0].split("(", 1)[0])
    return "TensorRT : " + symbol.split("<", 1)[0].split("(", 1)[0]


def verify_graphs(logical, archive):
    captures = {str(row["id"]): row for row in map(json.loads, (archive / "captures.ndjson").read_text().splitlines())}
    ids = ("0", "1", "2", "4", "5", "6")
    symbols = list(dict.fromkeys(node["symbol"] for case in ids for node in captures[case]["nodes"]))
    demangled = subprocess.run(["c++filt"], input="\n".join(symbols) + "\n",
                               text=True, capture_output=True, check=True).stdout.splitlines()
    names = dict(zip(symbols, demangled, strict=True))
    stats = {}
    for case in ids:
        capture = captures[case]
        graph = logical["cuda_captures"][case]
        nodes = {node["id"]: node for node in capture["nodes"]}
        order = [launch["id"] for launch in graph["launches"]]
        require(sorted(order) == sorted(nodes) and len(order) == len(nodes), f"Nœuds : {case}")
        require(sorted(capture["edges"]) == sorted([a, b, 0, 0, 0] for a, b in zip(order, order[1:])),
                f"Ordre : {case}")
        for launch in graph["launches"]:
            node = nodes[launch["id"]]
            require(node["type"] == "kernel" and {k: launch[k] for k in node["launch"]} == node["launch"]
                    and launch["symbol"] == names[node["symbol"]], f"Lancement : {case}/{launch['id']}")
        covered = []
        ranges = {}
        for item in graph["ranges"]:
            start, end = item["begin"], item["end"]
            covered.extend(range(start, end))
            names_in_range = [short_kernel(launch["symbol"]) for launch in graph["launches"][start:end]]
            ranges[item["stage"]] = {"begin": start, "end": end, "nodes": end - start,
                                     "families": list(dict.fromkeys(names_in_range))}
        require(covered == list(range(len(order))), f"Plages : {case}")
        stats[case] = {"route": graph["route"], "encode": graph["encode"], "first_block": graph["first_block"],
                       "nodes": len(order), "ranges": ranges}
    require(sum(row["nodes"] for row in stats.values()) == 502, "Total CUDA différent")
    return stats


def parts(logical):
    stages = {}
    for stage, record in logical["onnx_and_vulkan"].items():
        stages[stage] = {
            "nchw": [shape for _, shape in record["source_io"]],
            "cuda_precision_archived": logical["production_precisions"][stage],
            "ncnn_precision": "FP32 aux frontières des partitions",
            "weights_shapes": [record["initializers"][conv["initializers"][0]]["shape"]
                               for conv in record["convolutions"]],
            "onnx_source_sha256": record["source_sha256"],
        }
    return stages


def main():
    logical = load(LOGICAL)
    receipt = load(ARCHIVE / "receipt.json")
    capture_hash = sha(ARCHIVE / "captures.ndjson")
    module_hash = sha(ARCHIVE / "kirari_backend_tensorrt.so")
    require(capture_hash == logical["capture_sha256"] == receipt["trace_sha256"], "Capture non authentifiée")
    require(module_hash == logical["cuda_module_sha256"] == receipt["module_sha256"], "Module non authentifié")
    current_files = ("rife_native_pick.cu", "rife_native_net.cu", "rife_native_glue.cu", "rife_native_finish.cu",
                     "rife_fused_engine.cpp", "rife_fused_native.cpp", "tensorrt_rife_fused.cpp", "tensorrt_warp.cpp")
    exact_symbols = [logical["cuda_captures"]["2"]["launches"][i] for i in (0, 3, 54, 65, 67, 75)]
    data = {"capture_sha256": capture_hash, "module_sha256": module_hash,
            "current_cuda_sha256": {name: sha(SOURCE / name) for name in current_files},
            "frozen_resident_cuda_sha256": sha(FROZEN / "rife_native_resident.cuh"),
            "launches_total": 502, "graphs": verify_graphs(logical, ARCHIVE), "onnx_partitions": parts(logical),
            "selected_hybrid_symbols": exact_symbols}
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
