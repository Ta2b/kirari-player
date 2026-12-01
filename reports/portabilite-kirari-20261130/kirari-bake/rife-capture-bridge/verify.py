#!/usr/bin/env python3
"""Vérifie les frontières statiques du rejeu RIFE 4.25 mouvement."""

import argparse
import hashlib
import json
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[4]
REPORT = ROOT / "reports/portabilite-kirari-20261130"
PROBE = ROOT / "build/chantier-nvidia/graph-recipe-probe"
MODELS = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130/rife-motion-b2-stage-v1/models"
FULL = ROOT / "build/kirari-bake/rife-candidates"
PARTITIONS = ROOT / "build/kirari-bake/rife-capture-bridge-v1"
RECIPE = REPORT / "graph-recipe-probe/rife-replay/rife-425-replay-v1.json"
RECIPE_SHA = "c527bc0373fb84d935fce3e28c12dfd9c8482ff1c31afa0dff0ded0a072a6adf"
MANIFEST = "rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-motion.rifefused"
STAGES = {"E": "encode", **{f"B{k}": f"bloc{k}" for k in range(5)}}
SLANG_BOUNDARIES = {
    "cast": {"reads": ["rgb_a_f16", "rgb_b_f16"], "writes": ["rgb_a_f32", "rgb_b_f32"]},
    "entry": {"reads": ["rgb_a_f16", "rgb_b_f16", "time", "ea", "eb"], "writes": ["x0"]},
    **{f"glue{k}": {"reads": ["rgb_a_f16", "rgb_b_f16", "time", "ea", "eb",
                               *(f"y{i}" for i in range(k))], "writes": [f"x{k}"]}
       for k in range(1, 5)},
    "finish": {"reads": ["x4_flow_channels_24_to_27", "y4"], "writes": ["flow", "mask"]},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def checked_files(directory, hashes):
    require(all(Path(name).name == name and sha(directory / name) == digest
                for name, digest in hashes.items()), f"Empreinte invalide dans {directory}")


def onnx_boundary(value):
    tensor = value.type.tensor_type
    require(tensor.HasField("shape") and all(dim.dim_value > 0 for dim in tensor.shape.dim),
            f"Forme ONNX non statique pour {value.name}")
    return [onnx.TensorProto.DataType.Name(tensor.elem_type),
            [dim.dim_value for dim in tensor.shape.dim]]


def ncnn_boundary(path):
    header, counts, *layers = path.read_text().splitlines()
    layer_count, blob_count = map(int, counts.split())
    require(header == "7767517" and layer_count == len(layers), f"En-tête NCNN invalide dans {path}")
    defined, consumed, inputs = set(), set(), []
    for row in layers:
        kind, _, reads, writes, *arguments = row.split()
        nreads, nwrites = int(reads), int(writes)
        read = arguments[:nreads]
        written = arguments[nreads:nreads + nwrites]
        require(len(written) == nwrites and set(read) <= defined and not defined.intersection(written),
                f"Topologie NCNN invalide dans {path}")
        if kind == "Input":
            require(nreads == 0 and nwrites == 1, f"Entrée NCNN invalide dans {path}")
            inputs.extend(written)
        defined.update(written)
        consumed.update(read)
    require(len(defined) == blob_count, f"Nombre de blobs NCNN invalide dans {path}")
    return inputs, sorted(defined - consumed)


def capture_binding(generation_path, recipe):
    generation = load(generation_path)
    trace = PROBE / "production-v2/captures.ndjson"
    require(sha(trace) == recipe["capture_sha256"] == generation["trace_sha256"], "Capture différente")
    require(sha(generation_path.with_name("capture_schedule.inc")) == generation["generated_sha256"],
            "Ordonnanceur généré différent")
    captures = generation["captures"]
    require(captures.keys() == recipe["cuda_captures"].keys(), "Liste des captures différente")
    variants = [row for row in recipe["vulkan_variants"] if row["first_block"] == 0]
    schedules = {row["encode"]: row["stages"] for row in variants}
    require(generation["schedules"] == schedules, "Ordres générés différents")
    fallbacks = [row for row in recipe["vulkan_variants"] if row["first_block"] == 2]
    require({row["encode"] for row in fallbacks} == set(schedules) and
            all(not row["capture_ids"] for row in fallbacks) and
            generation["warm_first_block_2"] == "fallback segmenté, aucune capture",
            "Reprise à B2 sans preuve de capture")
    nodes = 0
    for key, row in captures.items():
        actual = recipe["cuda_captures"][key]
        require(row["mode"] == actual["encode"] and row["route"] == actual["route"],
                f"Clé de capture différente pour {key}")
        portable = []
        cursor = 0
        ranges = row["stages"]
        require(len(ranges) == len(actual["ranges"]), f"Nombre d’intervalles différent pour {key}")
        for mapped, raw in zip(ranges, actual["ranges"], strict=True):
            name, begin, end = (mapped[field] for field in ("stage", "begin", "end"))
            require((name, begin, end) == (raw["stage"], raw["begin"], raw["end"]) and
                    begin == cursor < end, f"Intervalle différent pour {key} {name}")
            require(mapped["portable_stages"] == name.split("+"), f"Découpage différent pour {key} {name}")
            opaque = (name in {"E(A)", "E(B)", "B0", "B1", "B2", "B3", "B4"} if row["route"] == "trt"
                      else name in {"B0", "B1", "B2"})
            require(mapped["opaque_cuda_plan"] is opaque, f"Opacité différente pour {key} {name}")
            portable.extend(mapped["portable_stages"])
            cursor = end
        prefix = {"Both": ["cast"], "Second": ["cast", "shift(B→A)"], "None": []}
        require(prefix[row["mode"]] + portable == schedules[row["mode"]] and
                cursor == len(actual["launches"]), f"Consommation divergente pour {key}")
        nodes += cursor
    require(nodes == generation["capture_nodes"] == 502, "Nombre de nœuds CUDA différent")
    require(generation["artifacts"] ==
            {name: row["artifact_sha256"] for name, row in recipe["onnx_and_vulkan"].items()},
            "Morceaux Vulkan de référence différents")
    return {"trace_sha256": generation["trace_sha256"], "nodes": nodes, "captures": captures,
            "schedules": schedules,
            "first_block_2": {"route": "segmented_fallback", "captured": False,
                              "schedules": {row["encode"]: row["stages"] for row in fallbacks}}}


def partitions(directory, recipe):
    records = recipe["onnx_and_vulkan"]
    model_manifest = MODELS / MANIFEST
    production_manifest = PROBE / "production-v2/profile/profil/.cache/kirari/modeles" / MANIFEST
    require(sha(model_manifest) == sha(production_manifest) == recipe["split_manifest_sha256"],
            "Manifeste RIFE mouvement différent")
    lines = model_manifest.read_text().splitlines()
    require(len(lines) == 12 and
            lines[:4] == ["kirari-rife-fused 1", "output motion", "size 1088 1920", "reduce 8 8 4 2 1"] and
            lines[4:10] == [f"piece {records[key]['source']}" for key in STAGES] and
            lines[11].split() == ["digests", *(records[key]["source_sha256"] for key in STAGES)],
            "Frontières différentes dans le manifeste RIFE mouvement")
    require(lines[10].split() == ["sizes", *(str((MODELS / records[key]["source"]).stat().st_size)
                                             for key in STAGES)], "Tailles ONNX différentes")
    result = {}
    for key, folder in STAGES.items():
        record = records[key]
        source = MODELS / record["source"]
        checked_files(MODELS, {source.name: record["source_sha256"]})
        model = onnx.shape_inference.infer_shapes(onnx.load(source), check_type=True, strict_mode=True)
        boundaries = [*model.graph.input, *model.graph.output]
        require(len(model.graph.input) == len(model.graph.output) == 1 and
                [onnx_boundary(value) for value in boundaries] == record["source_io"],
                f"Frontière ONNX différente pour {key}")
        path = directory / folder
        manifest_path = path / "manifest.json"
        manifest = load(manifest_path)
        audit = manifest["audit"]
        require(manifest["schema"] == 1 and audit["status"] == "audited" and
                audit["mode"] == "lift-fp32" and audit["sha256"] == record["source_sha256"] and
                audit["graph"] == source.name and audit["ncnn"]["proof"] == "cpu_loaded" and
                audit["ncnn"]["status"] == "pass",
                f"Provenance du paquet NCNN différente pour {key}")
        require(audit["inputs"] == [{"name": boundaries[0].name, "shape": record["source_io"][0][1], "dtype": "f32"}]
                and audit["onnx_outputs"] == [boundaries[1].name], f"Liaison ONNX différente pour {key}")
        inputs, outputs = ncnn_boundary(path / "model.param")
        require(inputs == [v["name"] for v in audit["ncnn"]["inputs"]] == ["in0"] and
                outputs == [v["name"] for v in audit["ncnn"]["outputs"]] == ["out0"],
                f"Liaison des blobs NCNN différente pour {key}")
        assets = {"model.param": audit["param_sha256"], "model.bin": audit["weights_sha256"]}
        checked_files(path, assets)
        dataflow = ({"E(A)": ["rgb_a_f32", "ea"], "E(B)": ["rgb_b_f32", "eb"]} if key == "E"
                    else {key: [f"x{key[1:]}", f"y{key[1:]}"]})
        result[key] = {"onnx": source.name, "onnx_sha256": record["source_sha256"], "dataflow": dataflow,
                       "onnx_boundary": dict(zip([v.name for v in boundaries], record["source_io"], strict=True)),
                       "ncnn_binding": {"input": "in0", "output": "out0", "precision": "f32",
                                        "shape_source": "onnx_inferred"},
                       "package_manifest_sha256": sha(manifest_path), "files": assets,
                       "qualification": "cpu_loaded"}
    return result


def refused_full_packages():
    refused = {}
    for version in ("4.25", "4.22_lite"):
        path = FULL / f"rife-{version}-1088x1920"
        manifest = load(path / "manifest.json")
        checked_files(path, manifest["artifacts"])
        inputs, outputs = ncnn_boundary(path / "model.param")
        require(manifest["kind"] == "rife-ncnn-candidate" and
                manifest["input"] == {"name": "in0", "shape": [1, 11, 1088, 1920]} and
                manifest["output"] == {"name": "out0", "shape": [1, 3, 1088, 1920]} and
                (inputs, outputs) == (["in0"], ["out0"]), f"Contrat du paquet entier différent pour {version}")
        refused[version] = {
            "manifest_sha256": sha(path / "manifest.json"),
            "input": manifest["input"], "output": manifest["output"],
            "reason": ["motion_flow_mask_required", "persistent_per_frame_encoding_required"],
        }
    return refused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", type=Path, default=PROBE / "kirari-convert-v1/rife/generation.json")
    parser.add_argument("--partitions", type=Path, default=PARTITIONS)
    args = parser.parse_args()
    require(sha(RECIPE) == RECIPE_SHA, "Inventaire RIFE différent")
    recipe = load(RECIPE)
    result = {
        "schema": 1,
        "status": "verified_static_boundary",
        "runtime_binding": "refused",
        "current_contract": {"input": {"pair": ["f16", [1, 11, 1088, 1920]]},
                             "outputs": {"flow": ["f16", [1, 4, 1088, 1920]],
                                         "mask": ["f16", [1, 1, 1088, 1920]]}},
        "capture": capture_binding(args.generation, recipe),
        "ncnn_partition_candidates": partitions(args.partitions, recipe),
        "unproven_slang_stages": SLANG_BOUNDARIES,
        "host_reuse_transition": {"step": "shift(B→A)", "reads": ["previous_eb"], "writes": ["ea"]},
        "refused_full_packages": refused_full_packages(),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
