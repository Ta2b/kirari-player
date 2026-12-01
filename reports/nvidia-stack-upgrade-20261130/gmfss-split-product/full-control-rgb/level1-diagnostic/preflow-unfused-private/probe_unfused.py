#!/usr/bin/env python3
"""Inventaire TensorRT des frontières matérialisées, sous contrôle d'identité."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import onnx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "preflow-taps-private"))
import capture_preflow as taps

cpu, pc, p = taps.cpu, taps.pc, taps.p
LOW, RESIZE, SCALED = cpu.COARSE_LOW, "__m3_precision__1109", cpu.COARSE
ARCHIVE_INFER = taps.ARCHIVE / "prefix-infer/layers.json"
ARCHIVE_BUILD = taps.ARCHIVE / "prefix-build/build.layers.json"
MARK = "--markUnfusedTensorsAsDebugTensors"
SUMMARY = "--saveAllDebugTensors=summary"


def signature(path, ready):
    parsed = pc.prefix_inspector(path)
    document = p.load(path)
    p.check(parsed["io"] == ready, "interfaces du préfixe")
    fields = ("Name", "LayerType", "TacticName", "Metadata", "StreamId")
    return [tuple(layer.get(field) for field in fields) for layer in document["Layers"]]


def boundaries(path):
    layers = p.load(path)["Layers"]
    wanted = {LOW: cpu.SHAPES[LOW], RESIZE: cpu.SHAPES[SCALED], **{
        name: taps.OUTPUTS[name] for name in taps.TAPS.values() if name != LOW}}
    edges = {
        name: [{"layer": i, "side": side, "binding": edge} for i, layer in enumerate(layers)
               for side in ("Inputs", "Outputs") for edge in layer[side] if edge["Name"] == name]
        for name in wanted
    }
    for name in (LOW, RESIZE):
        records = edges[name]
        p.check(len(records) == 2 and {row["side"] for row in records} == {"Inputs", "Outputs"},
                "lien matérialisé : " + name)
        p.check(all(row["binding"]["Datatype"] == "Float" and
                    tuple(row["binding"]["Dimensions"]) == wanted[name] and
                    "(Linear)" in row["binding"]["Format"] for row in records), "format : " + name)
    resize = [layer for layer in layers if layer["Name"] == "/flownet/Resize"]
    p.check(len(resize) == 1 and resize[0]["LayerType"] == "Resize" and
            [x["Name"] for x in resize[0]["Inputs"]] == [LOW] and
            [x["Name"] for x in resize[0]["Outputs"]] == [RESIZE], "Resize TensorRT identifié")
    return edges


def cpu_control(ready, oracle):
    model = onnx.load(taps.SOURCE)
    nodes = {node.name: node for node in model.graph.node}
    p.check(tuple(nodes["/flownet/Resize"].output) == (RESIZE,), "nom ONNX de la sortie Resize")
    targets = (LOW, RESIZE, SCALED)
    frames = np.fromfile(ready["translation_input"], "<f2").reshape(pc.INPUT_SHAPE)
    p.check(np.isfinite(frames).all() and p.mask.arr_sha(frames) == ready["translation_sha256"],
            "octets de l'entrée CPU")
    graph = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
    extractor = onnx.utils.Extractor(graph)
    prefix = extractor.extract_model([pc.INPUT], list(targets))
    session = p.mask.session(prefix.SerializeToString())
    values = dict(zip(targets, session.run(list(targets), {pc.INPUT: frames}), strict=True))
    for name, value in values.items():
        p.check(value.shape == (cpu.SHAPES[LOW] if name == LOW else cpu.SHAPES[SCALED]) and
                value.dtype == np.float32 and np.isfinite(value).all(), "contrat CPU : " + name)
    hashes = {name: p.mask.arr_sha(value) for name, value in values.items()}
    p.check(all(hashes[name] == oracle["tap_hashes"][name] for name in (LOW, SCALED)),
            "empreintes historiques de l'oracle CPU")
    resize = extractor.extract_model([LOW], [RESIZE, SCALED])
    session = p.mask.session(resize.SerializeToString())
    replay = session.run([RESIZE, SCALED], {LOW: values[LOW]})
    p.check(all(p.mask.arr_sha(value) == hashes[name]
                for name, value in zip((RESIZE, SCALED), replay, strict=True)),
            "fermeture de la coupe Resize à octets d'entrée communs")
    p.check(p.mask.arr_sha(values[RESIZE] * np.float32(2)) == hashes[SCALED],
            "fermeture du facteur deux")
    return hashes


def summary_inventory(summary):
    names = p.load(summary)["tensors"]
    candidates = {}
    for name, shape in ((LOW, cpu.SHAPES[LOW]), (RESIZE, cpu.SHAPES[SCALED])):
        # Les noms internes du listener peuvent différer de l'Inspector. Une forme
        # commune seule ne prouve aucune correspondance.
        matched = [item["name"] for item in names if item["type"] == "FLOAT"
                   and tuple(item["shape"]) == shape]
        candidates[name] = {"exact_name_count": matched.count(name), "same_shape_names": sorted(set(matched))}
    return {"callbacks": len(names), "candidates": candidates}


def execute(out, ready, old, expected, original_io, archived_signature, evidence):
    tmp = Path("/tmp")
    p.check(tmp.stat().st_dev != HERE.stat().st_dev and
            shutil.disk_usage(tmp).free > pc.SCRATCH_BUDGET and
            shutil.disk_usage(out.parent).free > pc.RECEIPTS_BUDGET, "budget des résultats")
    out.mkdir()
    with tempfile.TemporaryDirectory(prefix="kirari-preflow-unfused-", dir=tmp) as raw:
        scratch = Path(raw)
        build, quiet, observed = (scratch / phase for phase in ("build", "debug-off", "debug-on"))
        for folder in (build, quiet, observed):
            folder.mkdir()
        plan = build / "model.plan"
        summary = observed / "tensor_summary.json"
        source = Path(ready["translation_input"])
        proof = {**evidence, "historical_plan_sha256": old["prefix_plan"]["sha256"],
                 "status": "stopped", "identity_accepted": False}
        try:
            with p.split.gpu_lock(quiet=False):
                p.graphics_preflight(scratch)
                run = pc.rgb.gpu.run
                command = taps.build_argv(taps.SOURCE, build) + [MARK]
                run(command, build, "build", 540, file_cap=pc.PLAN_CAP)
                proof["plan_sha256"] = p.sha(plan)
                built = signature(build / "build.layers.json", original_io)
                proof["build_signature_matches_archive"] = built == archived_signature
                if built != archived_signature:
                    proof["status"] = "inspector_identity_rejected"
                    return 3
                for folder, options in ((quiet, []), (observed, [SUMMARY])):
                    run(taps.infer_argv(plan, source, folder) + options,
                        folder, "infer", 90, file_cap=pc.PLAN_CAP)
                    current = signature(folder / "layers.json", original_io)
                    stage = proof[folder.name] = {"signature_matches_archive": current == archived_signature}
                    if current != archived_signature or p.sha(plan) != proof["plan_sha256"]:
                        proof["status"] = "inspector_identity_rejected"
                        return 3
                    arrays = taps.read_historical_outputs(folder, ready["translation_sha256"], expected, stage)
                    if arrays is None:
                        proof["status"] = "identity_rejected"
                        return 3
                    del arrays
            proof["identity_accepted"] = True
            p.check(sum(q.stat().st_size for q in scratch.rglob("*") if q.is_file()) < pc.SCRATCH_BUDGET,
                    "budget des données temporaires")
            proof["inventory"] = summary_inventory(summary)
            proof["status"] = "inventory_only"
            return 0
        except Exception as error:
            proof["error"] = str(error)
            raise
        finally:
            # Aucun accès au résumé des callbacks avant le contrôle des deux rejeux.
            summary.unlink(missing_ok=True)
            p.dump(out / "decision.json", proof)
            pc.preserve(scratch, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-check", type=Path, metavar="NEW_JSON")
    mode.add_argument("--run-local-authorized", type=Path, metavar="NEW_FOLDER")
    args = parser.parse_args()
    ready, old, oracle, expected, original_io = taps.historical()
    data = p.TRTEXEC.read_bytes()
    p.check(p.sha(p.TRTEXEC) == ready["trtexec_sha256"] and
            p.sha(p.RUNTIME / "libnvinfer.so.11") == ready["trt_runtime_sha256"] and
            all(flag.encode() in data for flag in (MARK, SUMMARY.split("=")[0])),
            "binaire TensorRT de la recette et options debug")
    archived_signature = signature(ARCHIVE_INFER, original_io)
    p.check(archived_signature == signature(ARCHIVE_BUILD, original_io), "signature archivée")
    evidence = {"historical_inspector_sha256": p.sha(ARCHIVE_INFER), "historical_layers": len(archived_signature),
                "prefix_onnx_sha256": ready["prefix_sha256"], "trtexec_sha256": ready["trtexec_sha256"],
                "explicit_boundaries": boundaries(ARCHIVE_INFER), "gate_mask_flips": ready["gate_mask_flips"]}
    if args.cpu_check:
        p.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not args.cpu_check.exists(),
                "GPU masqué et sortie neuve")
        evidence["gpu_accessed"] = False
        evidence["cpu_sha256"] = cpu_control(ready, oracle)
        p.dump(args.cpu_check, evidence)
        return 0
    return execute(args.run_local_authorized.resolve(), ready, old, expected, original_io, archived_signature, evidence)


if __name__ == "__main__":
    sys.exit(main())
