#!/usr/bin/env python3
"""Instrumente le préfixe GMFlow mixte et refuse toute attribution sans identité."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "preflow-cpu-private"))
import probe_preflow as cpu

pc, p, tail = cpu.pc, cpu.p, cpu.tail
TAPS = {
    "coarse_avant_resize": cpu.COARSE_LOW,
    "coarse_apres_resize_fois_deux": cpu.COARSE,
    "warp_entree": cpu.WARP_INPUT,
    "warp_grille_normalisee": cpu.WARP_GRID,
    "warp_sortie": cpu.WARP_OUTPUT,
    "cle_correlation_locale": cpu.KEY,
    "residu_local": cpu.RESIDUAL,
    "add_28": cpu.FINE,
    "probabilites_propagation": cpu.PROP_PROB,
}
OUTPUTS = {**pc.OUTPUTS, **{name: cpu.SHAPES[name] for name in TAPS.values()}}
SOURCE = pc.PREPARED / "prefix.onnx"
ARCHIVE = pc.HERE / "gpu-v1"
ARCHIVE_DECISION = ARCHIVE / "decision.json"
PIN_ARCHIVE_DECISION = "fa1623b0038e3c8c2dd56128a22d99f96ccba5e88ae7b179d81645465037a5e9"
CPU_RECEIPT = cpu.HERE / "translation-cpu-v2.json"
PIN_CPU_RECEIPT = "4622145676c382deb4e0b4e35a35eca5dd3b75b7dd7ed71155cbb3de0e0143b6"
SCRATCH_CAP = 224 * 1024**2
RETAINED_CAP = pc.RECEIPTS_BUDGET + 1024**2
PLAN_CAP = pc.PLAN_CAP


def output_file(root, name):
    return root / tail.raw_name(name, "output", OUTPUTS[name])


def input_file(root):
    return root / p.m3.raw_filename(pc.INPUT, "input", pc.INPUT_SHAPE)


def historical():
    ready = pc.check_preflight()
    p.check(p.sha(ARCHIVE_DECISION) == PIN_ARCHIVE_DECISION and p.sha(CPU_RECEIPT) == PIN_CPU_RECEIPT,
            "empreintes des décisions précédentes")
    old, oracle = p.load(ARCHIVE_DECISION), p.load(CPU_RECEIPT)
    p.check(old["case"] == pc.CASE and old["byte_exact_effective_inputs"] and
            old["input_sha256"] == ready["translation_sha256"] == oracle["translation_sha256"] and
            ready["prefix_sha256"] == oracle["prefix_sha256"] and
            old["archived_whole_plan_sha256"] == oracle["archived_whole_plan_sha256"] and
            old["arms"]["prefix_flow_only_cpu_tail"]["mask_flips"] == [158, 156] and
            oracle["gate_mask_flips"] == ready["gate_mask_flips"] == 17, "mire et garde historiques")
    previous = {name: old["tap_sha256"][name] for name in pc.OUTPUTS}
    original_inspector = pc.prefix_inspector(ARCHIVE / "prefix-infer/layers.json")["io"]
    p.check(original_inspector == pc.prefix_inspector(ARCHIVE / "prefix-build/build.layers.json")["io"],
            "contrat d'interface historique")
    p.check({name: [mode, list(shape), dtype] for name, (mode, shape, dtype) in original_inspector.items()}
            == old["prefix_plan"]["inspector"]["io"], "Inspector historique attesté dans la décision")
    return ready, old, oracle, previous, original_inspector


def make_probe():
    source = onnx.load(SOURCE)
    contract = cpu.contract(source)
    model = onnx.ModelProto()
    model.CopyFrom(source)
    model.graph.output.extend(helper.make_tensor_value_info(name, cpu.F32, OUTPUTS[name])
                              for name in TAPS.values())
    onnx.checker.check_model(model, full_check=True)
    pc.declarations(model.graph.output, {name: (cpu.F32, shape) for name, shape in OUTPUTS.items()})
    restored = onnx.ModelProto()
    restored.CopyFrom(model)
    del restored.graph.output[len(pc.OUTPUTS):]
    p.check(restored == source, "seules les déclarations de sortie changent")
    p.check(len({output_file(Path("."), name) for name in OUTPUTS}) == len(OUTPUTS),
            "noms des bruts trtexec distincts")
    return model, {"nodes": len(source.graph.node), "initializers": len(source.graph.initializer),
                   "new_bindings": {role: {"name": name, "shape": OUTPUTS[name],
                                             "bytes": 4 * math.prod(OUTPUTS[name])}
                                    for role, name in TAPS.items()},
                   "source_body_unchanged": True, "local_contract": contract}


def inspector(path, expected_original):
    doc = p.load(path)
    expected = {**expected_original, **{name: ("Output", OUTPUTS[name], "Float") for name in TAPS.values()}}
    io = {}
    for row in doc["I/O Tensors"]:
        name = row["Name"]
        profile, = row["ProfileInfo"]
        p.check(name in expected and name not in io and row["Location"] == "Device" and
                row["IsShapeInferenceIO"] is False and re.search(r"\bkLINEAR\b", profile["Format"]),
                "binding et layout " + name)
        if name == pc.INPUT:
            p.check(all(tuple(profile[key]) == pc.INPUT_SHAPE for key in ("MinShape", "OptShape", "MaxShape")),
                    "profil fixe")
        io[name] = (row["IOMode"], tuple(row["Dimensions"]), row["DataType"])
    p.check(io == expected and doc["Layers"] and
            not any("tf32" in (layer.get("TacticName") or "").lower() for layer in doc["Layers"]),
            "types/formes et tactiques de la coupe")
    # Les métadonnées Format des liens internes peuvent devenir renseignées après désérialisation.
    layers = [(layer.get("Name"), layer.get("LayerType"), layer.get("TacticName"),
               layer.get("Metadata")) for layer in doc["Layers"]]
    return {"io": io, "layers": layers, "engine": p.m3.inspection(doc)}


def read_checked(path, shape, dtype):
    item_type = np.dtype(dtype)
    expected_size = item_type.itemsize * math.prod(shape)
    with path.open("rb") as source:
        raw = source.read(expected_size + 1)
    p.check(len(raw) == expected_size, "taille de " + path.name)
    array = np.frombuffer(raw, item_type).reshape(shape)
    p.check(np.isfinite(array).all(), "valeurs finies de " + path.name)
    return array, hashlib.sha256(raw).hexdigest()


def read_historical_outputs(folder, expected_input, expected_outputs, proof):
    p.check(set(expected_outputs) == set(pc.OUTPUTS), "liste complète des anciennes sorties")
    frames, input_sha = read_checked(input_file(folder), pc.INPUT_SHAPE, "<f2")
    old = {name: read_checked(output_file(folder, name), shape, "<f4") for name, shape in pc.OUTPUTS.items()}
    proof["effective_input"] = {"expected": expected_input, "observed": input_sha,
                                "match": input_sha == expected_input}
    proof["historical_outputs"] = {
        name: {"expected": expected_outputs[name], "observed": item[1], "match": expected_outputs[name] == item[1]}
        for name, item in old.items()
    }
    proof["identity_accepted"] = proof["effective_input"]["match"] and all(
        item["match"] for item in proof["historical_outputs"].values())
    if not proof["identity_accepted"]:
        return None
    return {pc.INPUT: frames, **{name: item[0] for name, item in old.items()}}


def read_taps(folder, proof):
    p.check(proof.get("identity_accepted") is True, "identité requise avant lecture des taps")
    values = {name: read_checked(output_file(folder, name), OUTPUTS[name], "<f4") for name in TAPS.values()}
    proof["extra_tap_shas"] = {name: digest for name, (_, digest) in values.items()}
    return {name: array for name, (array, _) in values.items()}


def same_input_attribution(model, arrays):
    # Chaque rejeu exécute les nœuds ONNX copiés, avec les octets capturés aux sources listées.
    recipes = [
        ("resize_fois_deux", (cpu.COARSE_LOW,), (cpu.COARSE,)),
        ("generation_grille_et_entree_warp", (pc.INPUT, cpu.COARSE), (cpu.WARP_GRID, cpu.WARP_INPUT)),
        ("echantillonnage", (cpu.WARP_INPUT, cpu.WARP_GRID), (cpu.WARP_OUTPUT,)),
        ("residu_correlation_locale", (pc.FEATURE, cpu.KEY), (cpu.RESIDUAL,)),
        ("add_28", (cpu.COARSE, cpu.RESIDUAL), (cpu.FINE,)),
        ("application_propagation", (cpu.FINE, cpu.PROP_PROB, pc.FEATURE), (pc.FLOW,)),
    ]
    report = {}
    for label, inputs, targets in recipes:
        session, spec = cpu.cut(model, inputs, targets)
        observed = cpu.run(session, targets, arrays)
        report[label] = {"cut": spec, "outputs": {
            name: {"stats": pc.difference(arrays[name], value),
                   "cpu_sha256": p.mask.arr_sha(value), "tap_sha256": p.mask.arr_sha(arrays[name]),
                   "byte_exact": p.mask.arr_sha(value) == p.mask.arr_sha(arrays[name])}
            for name, value in observed.items()}}
    return report


def reference_taps(model, frames, oracle):
    session = p.mask.session(model.SerializeToString())
    values = cpu.run(session, tuple(OUTPUTS), {pc.INPUT: frames})
    p.check(all(p.mask.arr_sha(value) == oracle["tap_hashes"][name] for name, value in values.items()),
            "taps CPU instrumentés au byte près")
    return values


def prefix_only_quality(arrays):
    apply, _ = tail.make_cut()
    cnn = p.mask.session(str(tail.FIXTURE / "cnn.onnx"))
    reference = {name: pc.rgb.load_array(tail.FIXTURE / f"flow{i}-oracle.f32", "<f4", p.m3.OUTPUTS[role])
                 for i, (name, role) in enumerate(zip(tail.OUTS, tail.ROLES, strict=True))}
    truth = np.fromfile(tail.FIXTURE / "masks.u8", "u1").reshape(2, 576, 960)
    baseline = p.load(tail.BASE)
    logits, = cnn.run([tail.LOGITS_CNN], {pc.FLOW: arrays[pc.FLOW], pc.FEATURE: arrays[pc.FEATURE]})
    outputs = apply.run(list(tail.OUTS), {pc.FLOW: arrays[pc.FLOW], tail.LOGITS: logits})
    return tail.quality(dict(zip(tail.OUTS, outputs, strict=True)), reference, truth, baseline)


def build_argv(probe, folder):
    argv = pc.build_command(folder)
    effective = [f"--onnx={probe}" if arg.startswith("--onnx=") else arg for arg in argv]
    variable = {"--onnx", "--saveEngine", "--exportLayerInfo", "--timingCacheFile"}
    historical_argv = p.load(ARCHIVE / "prefix-build/build.argv.json")
    current = [item for item in effective if item.split("=", 1)[0] not in variable]
    archived = [item for item in historical_argv if item.split("=", 1)[0] not in variable]
    p.check(current == archived, "options et ordre de la recette historique")
    return effective


def infer_argv(plan, source, folder):
    return [str(p.TRTEXEC), f"--loadEngine={plan}", f"--loadInputs={pc.INPUT}:{source}", "--warmUp=0",
            "--duration=0", "--iterations=1", "--dumpRawBindingsToFile", f"--exportLayerInfo={folder / 'layers.json'}"]


def execute(destination, model, contract, ready, old, oracle, expected, original_io, timeout):
    tmp = Path("/tmp")
    p.check(tmp.stat().st_dev != HERE.stat().st_dev and shutil.disk_usage(tmp).free > SCRATCH_CAP and
            shutil.disk_usage(destination.parent).free > RETAINED_CAP and not destination.exists(),
            "budget temporaire et dossier de résultat neuf")
    destination.mkdir()
    with tempfile.TemporaryDirectory(prefix="kirari-preflow-taps-", dir=tmp) as raw:
        scratch = Path(raw)
        build, infer = (scratch / phase for phase in ("build", "infer"))
        build.mkdir()
        infer.mkdir()
        probe = scratch / "prefix-taps.onnx"
        onnx.save(model, probe)
        plan = build / "model.plan"
        source = Path(ready["translation_input"])
        proof = {"scope": "Préfixe séparé instrumenté, mire translation", "case": pc.CASE,
                 "baseline_decision_sha256": PIN_ARCHIVE_DECISION, "prefix_sha256": ready["prefix_sha256"],
                 "instrumented_onnx_sha256": p.sha(probe), "historical_plan_sha256": old["prefix_plan"]["sha256"],
                 "contract": contract, "gate_mask_flips": ready["gate_mask_flips"], "identity_accepted": False,
                 "oracle_receipt_sha256": PIN_CPU_RECEIPT, "status": "stopped"}
        try:
            with p.split.gpu_lock(quiet=False):
                p.graphics_preflight(scratch)
                pc.rgb.gpu.run(build_argv(probe, build), build, "build", timeout, file_cap=PLAN_CAP)
                proof["plan_sha256"] = p.sha(plan)
                built = inspector(build / "build.layers.json", original_io)
                pc.rgb.gpu.run(infer_argv(plan, source, infer), infer, "infer", 90, file_cap=PLAN_CAP)
                actual = inspector(infer / "layers.json", original_io)
                p.check(actual == built and p.sha(plan) == proof["plan_sha256"], "plan et Inspector rejoués")
                proof["inspector"] = {"io": actual["io"], "engine": actual["engine"],
                                      "build_sha256": p.sha(build / "build.layers.json"),
                                      "inference_sha256": p.sha(infer / "layers.json")}
            p.check(sum(q.stat().st_size for q in scratch.rglob("*") if q.is_file()) < SCRATCH_CAP,
                    "budget temporaire")
            arrays = read_historical_outputs(infer, ready["translation_sha256"], expected, proof)
            if arrays is None:
                proof["status"] = "identity_rejected"
                return 3
            proof["status"] = "identity_accepted_attribution_pending"
            arrays.update(read_taps(infer, proof))
            proof["prefix_quality"] = prefix_only_quality(arrays)
            prior = old["arms"]["prefix_trt_cnn_apply_cpu"]
            p.check(proof["prefix_quality"] == prior, "score du préfixe historique à aval CPU")
            cpu_values = reference_taps(model, arrays[pc.INPUT], oracle)
            proof["taps_vs_independent_cpu"] = {
                name: pc.difference(arrays[name], value) for name, value in cpu_values.items()
            }
            proof["same_input_attribution"] = same_input_attribution(model, arrays)
            proof["status"] = "attributed"
            return 0
        except Exception as error:
            proof["error"] = str(error)
            raise
        finally:
            p.dump(destination / "decision.json", proof)
            pc.preserve(scratch, destination)


def cpu_check(model, contract, ready, oracle, expected, original_io, destination):
    p.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not destination.exists(),
            "GPU masqué et fichier de reçu neuf")
    p.check(shutil.disk_usage("/tmp").free > SCRATCH_CAP, "capacité de test temporaire")
    frames = np.fromfile(ready["translation_input"], "<f2").reshape(pc.INPUT_SHAPE)
    arrays = reference_taps(model, frames, oracle)
    with tempfile.TemporaryDirectory(prefix="kirari-preflow-taps-cpu-", dir="/tmp") as raw:
        scratch = Path(raw)
        built = build_argv(scratch / "prefix-taps.onnx", scratch)
        # Reproduit les 11 bindings du contrat sans prétendre exécuter TensorRT.
        sample = p.load(ARCHIVE / "prefix-infer/layers.json")
        profile = next(row["ProfileInfo"] for row in sample["I/O Tensors"] if row["IOMode"] == "Output")
        sample["I/O Tensors"].extend(
            {"Name": name, "IOMode": "Output", "DataType": "Float", "Dimensions": shape, "Location": "Device",
             "IsShapeInferenceIO": False, "ProfileInfo": profile}
            for name, shape in OUTPUTS.items() if name not in pc.OUTPUTS)
        fixture = scratch / "cpu-inspector-fixture.json"
        p.dump(fixture, sample)
        inspector(fixture, original_io)
        frames.tofile(input_file(scratch))
        for name, array in arrays.items():
            array.tofile(output_file(scratch, name))
        red = {}
        p.check(read_historical_outputs(scratch, ready["translation_sha256"], expected, red) is None and
                red["effective_input"]["match"] and not any(
                    record["match"] for record in red["historical_outputs"].values()),
                "les bruts CPU sont refusés contre les deux SHA historiques TensorRT")
        controlled = {name: oracle["tap_hashes"][name] for name in pc.OUTPUTS}
        green = {}
        verified = read_historical_outputs(scratch, ready["translation_sha256"], controlled, green)
        p.check(verified is not None, "témoin positif CPU réservé à l'autotest")
        verified.update(read_taps(scratch, green))
        failures = {}
        for name in pc.OUTPUTS:
            path = output_file(scratch, name)
            with path.open("r+b") as data:
                original = data.read(1)
                data.seek(0)
                data.write(bytes([original[0] ^ 1]))
            gate = {}
            p.check(read_historical_outputs(scratch, ready["translation_sha256"], controlled, gate) is None and
                    gate["effective_input"]["match"] and gate["historical_outputs"][name]["match"] is False and
                    all(item["match"] for n, item in gate["historical_outputs"].items() if n != name),
                    "un seul octet modifié doit empêcher l'attribution")
            failures[name] = gate
            arrays[name].tofile(path)
        with input_file(scratch).open("r+b") as data:
            original = data.read(1)
            data.seek(0)
            data.write(bytes([original[0] ^ 1]))
        changed_input = {}
        p.check(read_historical_outputs(scratch, ready["translation_sha256"], controlled, changed_input) is None
                and changed_input["effective_input"]["match"] is False
                and all(item["match"] for item in changed_input["historical_outputs"].values()),
                "un octet de mire modifié doit empêcher l'attribution")
    attribution = same_input_attribution(model, verified)
    p.check(all(row["byte_exact"] for stage in attribution.values() for row in stage["outputs"].values()),
            "attribution CPU fermée à l'octet pour chaque coupe")
    quality = prefix_only_quality(verified)
    p.check(quality["exact_flows"] and quality["mask_flips"] == [0, 0], "garde M3 du contrôle CPU")
    p.dump(destination, {"gpu": False, "status": "cpu_preflight_pass", "contract": contract,
                         "gate_mask_flips": ready["gate_mask_flips"], "baseline_decision_sha256": PIN_ARCHIVE_DECISION,
                         "prefix_sha256": ready["prefix_sha256"], "cpu_oracle_rejection_vs_historical_trt": red,
                         "cpu_only_positive_gate": green, "single_byte_mutations_rejected": failures,
                         "effective_input_mutation_rejected": changed_input,
                         "same_input_cpu_attribution": attribution, "cpu_quality": quality,
                         "inspector_fixture_contract": True, "historical_recipe_matches": bool(built)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-check", type=Path, metavar="NEW_JSON")
    mode.add_argument("--run-local-authorized", type=Path, metavar="NEW_FOLDER")
    parser.add_argument("--build-timeout", type=int, default=540)
    args = parser.parse_args()
    p.check(60 <= args.build_timeout <= 900, "borne de construction 60 à 900 s")
    ready, old, oracle, expected, original_io = historical()
    model, contract = make_probe()
    if args.cpu_check:
        cpu_check(model, contract, ready, oracle, expected, original_io, args.cpu_check.resolve())
        print("Prévol CPU, coupures exactes et refus SHA vérifiés.")
        return 0
    return execute(args.run_local_authorized.resolve(), model, contract, ready, old, oracle, expected,
                   original_io, args.build_timeout)


if __name__ == "__main__":
    sys.exit(main())
