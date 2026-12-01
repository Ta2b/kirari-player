#!/usr/bin/env python3
"""Associe une capture CUDA SPAN attestée à une recette exécutable Slang–NCNN."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE.parent / "graph-recipe-probe"
sys.path[:0] = [str(PREVIOUS), str(HERE.parent / "ncnn-mnn")]
from prepare_span_replay_gpu import capture_plan
from probe import check_output, run_ncnn_vulkan
from span_replay_oracle import digest, require
from span_vertical_recipe import validate

WORK = ROOT / "build/chantier-nvidia/graph-recipe-probe"
SOURCE = WORK / "production-v2"
FIXTURE = WORK / "span-vulkan-replay-v1/auto-full-b128"
INPUT_SHAPE = (1, 3, 1080, 1920)
OUTPUT_SHAPE = (1, 3, 2160, 3840)


def load(path):
    return json.loads(path.read_text())


def convert(package, fixture, recipe_path, trace):
    archived = load(fixture / "fixture.json")
    recipe = load(recipe_path)
    require(archived["shape_internal"] == [540, 960] and archived["band"] == 128
            and archived["shape_rgb"] == list(OUTPUT_SHAPE),
            "La fixture ne correspond pas au profil SPAN capturé")
    stages, capture = capture_plan(recipe_path, trace, {"sha256": archived["model_sha256"]}, 540, 960, 128)
    require(capture == archived["source_capture"], "La fixture et la capture SPAN ne correspondent pas")
    require(recipe["tail_outside_capture"]["op"] == "pixel", "Épilogue externe à la capture inconnu")
    require(set(stage["op"] for stage in stages) == {"conv_1", "c1_relu", "c2_relu", "c3_gate", "c3_gate_cat"},
            "Opération CUDA SPAN sans correspondance")
    trace_graphs = {str(row["id"]): row for row in map(json.loads, trace.read_text().splitlines())}
    aliases = {}
    for graph_id, expected in recipe["mappings"].items():
        if graph_id == str(capture["graph"]):
            continue
        order = validate(stages, trace_graphs[graph_id])
        require(order == expected, f"La capture SPAN {graph_id} ne suit pas la même recette")
        aliases[graph_id] = {"node_order": order, "proof": "same_recipe_topology"}
    manifest_path = package / "manifest.json"
    manifest = load(manifest_path)
    audit = manifest["audit"]
    require(manifest["schema"] == 1 and audit["status"] == "audited" and audit["mode"] == "lift-fp32",
            "Le paquet ne porte pas le prévol NCNN FP32 requis")
    require(audit["sha256"] == archived["model_sha256"],
            "Le paquet NCNN et le graphe CUDA ne correspondent pas au même modèle")
    require(audit["inputs"] == [{"name": "input", "shape": list(INPUT_SHAPE), "dtype": "f32"}]
            and len(audit["ncnn"]["inputs"]) == len(audit["ncnn"]["outputs"]) == 1,
            "La frontière du réseau NCNN ne correspond pas à la recette SPAN")
    shaders = [shader for shader in manifest["shaders"] if shader["path"] == "shaders/layout.spv"]
    require(len(shaders) == 1 and shaders[0]["entry"] == "main", "Shader de disposition Slang absent")
    shader = shaders[0]
    require(shader["source_sha256"] == digest(HERE / "span_layout.slang"),
            "Source Slang différente de la recette")
    files = {
        "model.param": audit["param_sha256"], "model.bin": audit["weights_sha256"],
        shader["path"]: shader["sha256"],
    }
    for path, want in files.items():
        require(digest(package / path) == want, f"Empreinte invalide dans le paquet : {path}")
    inputs = {"X.raw": archived["files"]["X.raw"], "reference.raw": archived["oracle_sha256"]}
    for path, want in inputs.items():
        require(digest(fixture / path) == want, f"Empreinte de la fixture invalide : {path}")
    nodes = [
        {"id": node, "op": stage["op"], "wave": stage["wave"], "block": stage["model_block"],
         "rows": stage["rows"], "reads": stage["reads"], "writes": stage["writes"]}
        for node, stage in zip(capture["node_order"], stages, strict=True)
    ]
    return {
        "schema": 1,
        "model_sha256": archived["model_sha256"],
        "cuda": {**capture, "nodes": nodes, "same_recipe_captures": aliases,
                 "counts_by_op": dict(Counter(node["op"] for node in nodes)),
                 "tail_outside_capture": recipe["tail_outside_capture"]},
        "target": {
            "profile": "span-slang-ncnn-fp32",
            "scope": "Cadre entier. Le réseau NCNN réalise le corps et l'épilogue SPAN.",
            "package_manifest_sha256": digest(manifest_path),
            "files": files,
            "stages": [
                {"engine": "slang", "op": "rgb_interleaved_to_planar", "reads": ["rgb_in"],
                 "writes": ["span_in"], "shape": list(INPUT_SHAPE)},
                {"engine": "ncnn", "op": "span", "reads": ["span_in"], "writes": ["span_out"],
                 "input_shape": list(INPUT_SHAPE), "output_shape": list(OUTPUT_SHAPE)},
                {"engine": "slang", "op": "rgb_planar_to_interleaved", "reads": ["span_out"],
                 "writes": ["rgb_out"], "shape": list(OUTPUT_SHAPE)},
            ],
        },
        "fixture": inputs,
    }


def replay(route, package, fixture, runner):
    source = np.memmap(fixture / "X.raw", mode="r", dtype="<f4", shape=INPUT_SHAPE)
    half = source.astype("<f2")
    require(np.isfinite(half).all() and np.array_equal(source, half.astype("<f4")),
            "Le témoin SPAN d'origine n'est pas représentable exactement en FP16")
    reference = np.memmap(fixture / "reference.raw", mode="r", dtype="<f4", shape=OUTPUT_SHAPE)
    args = SimpleNamespace(
        runner=runner, require_gpu=True, device_index=0, vendor="0x10de", device_name="NVIDIA GeForce RTX 4070 Ti",
        model=package / "model.param", weights=package / "model.bin",
        precision="fp32", slang_layout=package / "shaders/layout.spv", timeout=90,
    )
    actual, runtime = run_ncnn_vulkan(args, half, OUTPUT_SHAPE, 0)
    require(runtime.get("borrowed_kirari_vkdevice") is True,
            "Le rejeu exige le VkDevice créé par Kirari")
    require(runtime["slang_layout"]["shader_sha256"] == route["target"]["files"]["shaders/layout.spv"],
            "Le rejeu utilise un autre shader Slang")
    parity = check_output(actual, reference, 1e-4, 1e-4)
    return {"runner_sha256": digest(runner), "runtime": runtime, "parity": parity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--capture", type=Path, default=SOURCE / "captures.ndjson")
    parser.add_argument("--recipe", type=Path, default=SOURCE / "span-c64-vertical-recipe.json")
    parser.add_argument("--runner", type=Path, help="Exécuter le rejeu sous les verrous GPU Kirari")
    args = parser.parse_args()
    require(not args.out.exists(), "Le reçu de sortie doit être neuf")
    route = convert(args.package, args.fixture, args.recipe, args.capture)
    if args.runner:
        route["execution"] = replay(route, args.package, args.fixture, args.runner)
    with args.out.open("x") as stream:
        json.dump(route, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{len(route['cuda']['nodes'])} nœuds CUDA ; {len(route['target']['stages'])} étapes de la recette Vulkan")
    return int(args.runner is not None and not route["execution"]["parity"]["pass"])


if __name__ == "__main__":
    raise SystemExit(main())
