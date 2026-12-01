#!/usr/bin/env python3
"""Attribution GMFlow niveau 1 sur le préfixe mixte et les deux isolats TensorRT v4."""

import argparse
from collections import Counter
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np
import onnx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import isolated_tail as tail

p, rgb = tail.p, tail.rgb
SOURCE = rgb.gpu.MODEL
PREPARED = HERE / "prepared"
V4 = HERE.parent / "isolated-tail-gpu-v4"
FLOW, FEATURE, LOGITS = tail.FLOW, tail.FEATURE, tail.LOGITS
OUTS = tail.OUTS
INPUT = "frames"
INPUT_SHAPE = tuple(p.m3.SHAPE)
OUTPUTS = {FLOW: tail.FLOW_SHAPE, FEATURE: tail.FEATURE_SHAPE}
CASE = tail.CASE
PLAN_CAP = 96 * 1024**2
SCRATCH_BUDGET = 320 * 1024**2
RECEIPTS_BUDGET = 24 * 1024**2


def declarations(graph, expected):
    types = {v.name: (v.type.tensor_type.elem_type,
                      tuple(d.dim_value for d in v.type.tensor_type.shape.dim)) for v in graph}
    p.check(types == expected, "déclarations ONNX du préfixe")


def make_prefix():
    model = onnx.load(SOURCE)
    original = model.graph
    declarations(original.input, {INPUT: (onnx.TensorProto.FLOAT16, INPUT_SHAPE)})
    producers = {value: index for index, node in enumerate(original.node) for value in node.output if value}
    initializers = {item.name: item for item in original.initializer}
    seen, indexes, weights, todo = {"", INPUT}, set(), set(), list(OUTPUTS)
    while todo:
        value = todo.pop()
        if value in seen:
            continue
        seen.add(value)
        if value in initializers:
            weights.add(value)
            continue
        p.check(value in producers, "dépendance du préfixe " + value)
        index = producers[value]
        if index not in indexes:
            indexes.add(index)
            todo.extend(original.node[index].input)
    p.check(all(name in producers for name in (*OUTPUTS, LOGITS, *OUTS)) and
            max(indexes) == producers[FLOW] < min(producers[name] for name in (LOGITS, *OUTS)),
            "frontières topologiques du préfixe")
    kept = [original.node[i] for i in sorted(indexes)]
    kept_weights = [item for item in original.initializer if item.name in weights]
    cut = onnx.helper.make_graph(kept, "gmflow-mixed-level1-prefix",
                                list(original.input),
                                [onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
                                 for name, shape in OUTPUTS.items()],
                                initializer=kept_weights)
    available = {INPUT, "", *(weight.name for weight in kept_weights), *(v for node in kept for v in node.output)}
    cut.value_info.extend(v for v in original.value_info if v.name in available and v.name not in (*OUTPUTS, INPUT))
    candidate = onnx.ModelProto()
    candidate.CopyFrom(model)
    candidate.graph.CopyFrom(cut)
    onnx.checker.check_model(candidate, full_check=True)
    p.check(all(a.SerializeToString() == original.node[index].SerializeToString()
                for a, index in zip(candidate.graph.node, sorted(indexes), strict=True)) and
            all(a.SerializeToString() == initializers[a.name].SerializeToString()
                for a in candidate.graph.initializer), "nœuds/poids copiés à l'identique")
    source_taps = {name: {"producer_index": producers[name], "node": original.node[producers[name]].name,
                          "op": original.node[producers[name]].op_type, "dtype": "Float", "shape": shape}
                   for name, shape in OUTPUTS.items()}
    scope = {"source_nodes": len(original.node), "source_initializers": len(original.initializer),
             "prefix_nodes": len(indexes), "prefix_initializers": len(weights),
             "prefix_ops": dict(sorted(Counter(n.op_type for n in kept).items())),
             "taps": source_taps, "has_tail_nodes": False, "input_exact": True}
    return candidate, scope


def v4_attestation():
    decision = p.load(V4 / "decision.json")
    p.check(decision["case"] == CASE and decision["byte_exact_effective_inputs"]
            and decision["fixture_sha256"] == p.sha(tail.FIXTURE / "receipt.json"),
            "attestation de la fixture v4")
    out = {}
    archived = {"cnn": "cnn-oracle-inputs", "apply": "apply-trt-logits"}
    for stage in tail.SPEC:
        path = V4 / stage / "model.plan"
        layers = path.parent / "layers.json"
        inspection = tail.inspect(stage, layers)
        p.check(p.sha(path) == decision["plans"][stage]
                and inspection == tail.inspect(stage, V4 / archived[stage] / "layers.json"),
                "plan/relecture v4 " + stage)
        out[stage] = {"plan": str(path), "sha256": p.sha(path), "bytes": path.stat().st_size,
                      "inspector_sha256": p.sha(layers), "io": inspection[0]}
    return out


def input_source(receipt):
    manifest = p.load(p.CPU / "manifest.json")
    entry = manifest["cases"][CASE]
    path = p.CPU / CASE / "input.f16"
    p.check(p.sha(p.CPU / "manifest.json") == p.mask.MANIFEST_SHA
            and p.sha(path) == entry["input_sha256"] == receipt["input_sha256"]
            and path.stat().st_size == 2 * math.prod(INPUT_SHAPE), "entrée manifeste translation")
    return path


def write_preflight():
    receipt = tail.preflight()
    source = input_source(receipt)
    tails = v4_attestation()
    prefix, proof = make_prefix()
    if PREPARED.exists():
        check_preflight()
        return
    PREPARED.mkdir()
    prefix_path = PREPARED / "prefix.onnx"
    onnx.save(prefix, prefix_path)
    p.dump(PREPARED / "receipt.json", {
        "scope": "Coupe ONNX statique, aucune utilisation GPU ni identité postulée avec le TensorRT entier.",
        "case": CASE, "source_model": str(SOURCE), "source_sha256": p.sha(SOURCE),
        "prefix_sha256": p.sha(prefix_path), "prefix_onnx_bytes": prefix_path.stat().st_size,
        "prefix": proof, "translation_input": str(source), "translation_sha256": p.sha(source),
        "flow_and_feature_output_bytes": 4 * sum(math.prod(shape) for shape in OUTPUTS.values()),
        "fixture_sha256": p.sha(tail.FIXTURE / "receipt.json"), "v4_tail_plans": tails,
        "trtexec_sha256": p.sha(p.TRTEXEC), "trt_runtime_sha256": p.sha(p.RUNTIME / "libnvinfer.so.11"),
        "gpu_accessed": False, "gate_mask_flips": rgb.gpu.MAX_MASK_FLIPS,
        "scratch_budget_bytes": SCRATCH_BUDGET, "persistent_logs_budget_bytes": RECEIPTS_BUDGET,
    })


def check_preflight():
    fixture = tail.preflight()
    current = p.load(PREPARED / "receipt.json")
    prefix = PREPARED / "prefix.onnx"
    p.check(p.sha(prefix) == current["prefix_sha256"] and p.sha(SOURCE) == current["source_sha256"]
            and p.sha(input_source(fixture)) == current["translation_sha256"]
            and p.sha(tail.FIXTURE / "receipt.json") == current["fixture_sha256"]
            and v4_attestation() == current["v4_tail_plans"]
            and rgb.gpu.MAX_MASK_FLIPS == current["gate_mask_flips"], "prévol de rejeu")
    model = onnx.load(prefix)
    declarations(model.graph.input, {INPUT: (onnx.TensorProto.FLOAT16, INPUT_SHAPE)})
    declarations(model.graph.output, {name: (onnx.TensorProto.FLOAT, shape) for name, shape in OUTPUTS.items()})
    return current


def build_command(scratch):
    command = rgb.gpu.build_command(scratch)
    return [f"--onnx={PREPARED / 'prefix.onnx'}" if arg.startswith("--onnx=") else arg for arg in command]


def prefix_inspector(path):
    document = p.load(path)
    expected = {INPUT: ("Input", INPUT_SHAPE, "Half"),
                **{name: ("Output", shape, "Float") for name, shape in OUTPUTS.items()}}
    io = {}
    for row in document["I/O Tensors"]:
        name = row["Name"]
        profile, = row["ProfileInfo"]
        p.check(name in expected and name not in io and row["Location"] == "Device"
                and not row["IsShapeInferenceIO"] and bool(re.search(r"\bkLINEAR\b", profile["Format"])),
                "layout du préfixe " + name)
        row_shape = tuple(row["Dimensions"])
        if name == INPUT:
            p.check(all(tuple(profile[key]) == INPUT_SHAPE for key in ("MinShape", "OptShape", "MaxShape")),
                    "profil fixe du préfixe")
        io[name] = (row["IOMode"], row_shape, row["DataType"])
    p.check(io == expected and document["Layers"] and
            not any("tf32" in (layer.get("TacticName") or "").lower() for layer in document["Layers"]),
            "types/formes et tactiques Inspector du préfixe")
    return {"io": io, "engine": p.m3.inspection(document)}


def run_prefix(scratch, source, timeout):
    engine = scratch / "prefix-build"
    engine.mkdir()
    rgb.gpu.run(build_command(engine), engine, "build", timeout, file_cap=PLAN_CAP)
    plan = engine / "model.plan"
    plan_hash = p.sha(plan)
    review = prefix_inspector(engine / "build.layers.json")
    execute = scratch / "prefix-infer"
    execute.mkdir()
    argv = [str(p.TRTEXEC), f"--loadEngine={plan}", f"--loadInputs={INPUT}:{source}", "--warmUp=0",
            "--duration=0", "--iterations=1", "--dumpRawBindingsToFile",
            f"--exportLayerInfo={execute / 'layers.json'}"]
    rgb.gpu.run(argv, execute, "infer", 90)
    p.check(prefix_inspector(execute / "layers.json") == review and p.sha(plan) == plan_hash,
            "Inspector et préfixe rejoués")
    effective = execute / p.m3.raw_filename(INPUT, "input", INPUT_SHAPE)
    p.check(p.sha(effective) == p.sha(source), "entrée effective du préfixe")
    effective.unlink()
    tensors = {name: execute / tail.raw_name(name, "output", shape) for name, shape in OUTPUTS.items()}
    for name, path in tensors.items():
        p.check(path.stat().st_size == 4 * math.prod(OUTPUTS[name]), "sortie du préfixe " + name)
    return tensors, {"sha256": plan_hash, "bytes": plan.stat().st_size, "inspector": review}


def load(name, file):
    shape = {**OUTPUTS, LOGITS: tail.LOGIT_SHAPE}[name]
    return rgb.load_array(file, "<f4", shape)


def difference(actual, expected):
    return tail.stats(actual.astype(np.float64) - expected)


def attribute(paths, logits_gpu, pair_gpu):
    flow_actual, feature_actual = (load(name, paths[name]) for name in (FLOW, FEATURE))
    flow_oracle, feature_oracle, logits_oracle = (
        load(name, tail.FIXTURE / file) for name, file in
        ((FLOW, "flow.f32"), (FEATURE, "feature.f32"), (LOGITS, "logits.f32")))
    cut, _ = tail.make_cut()
    cnn = p.mask.session(str(tail.FIXTURE / "cnn.onnx"))

    def apply(flow, logits):
        return dict(zip(OUTS, cut.run(list(OUTS), {FLOW: flow, LOGITS: logits}), strict=True))

    def predict(flow, feature):
        result, = cnn.run([tail.LOGITS_CNN], {FLOW: flow, FEATURE: feature})
        p.check(np.isfinite(result).all(), "logits du CNN CPU finis")
        return result

    reference = {name: rgb.load_array(tail.FIXTURE / f"flow{i}-oracle.f32", "<f4", p.m3.OUTPUTS[role])
                 for i, (name, role) in enumerate(zip(OUTS, tail.ROLES, strict=True))}
    truth = np.fromfile(tail.FIXTURE / "masks.u8", "u1").reshape(2, 576, 960)
    baseline = p.load(tail.BASE)
    whole, original = rgb.checked_capture()
    whole_pair = dict(zip(OUTS, (original[role] for role in tail.ROLES), strict=True))
    del original
    expected_cnn = predict(flow_oracle, feature_oracle)
    p.check(p.mask.arr_sha(expected_cnn) == p.mask.arr_sha(logits_oracle), "CNN CPU oracle inchangé")
    same_cnn = predict(flow_actual, feature_actual)
    arms = {
        "prefix_cnn_apply_trt": pair_gpu,
        "prefix_cnn_trt_apply_cpu": apply(flow_actual, logits_gpu),
        "prefix_trt_cnn_apply_cpu": apply(flow_actual, same_cnn),
        "prefix_flow_only_cpu_tail": apply(flow_actual, predict(flow_actual, feature_oracle)),
        "prefix_feature_only_cpu_tail": apply(flow_oracle, predict(flow_oracle, feature_actual)),
        "prefix_flow_oracle_logits_cpu_apply": apply(flow_actual, logits_oracle),
        "oracle_flow_prefix_logits_cpu_apply": apply(flow_oracle, logits_gpu),
        "published_full_mixed": whole_pair,
    }
    return {
        "taps_vs_independent_oracle": {"flow": difference(flow_actual, flow_oracle),
                                       "feature": difference(feature_actual, feature_oracle),
                                       "logits": difference(logits_gpu, logits_oracle)},
        "cnn_trt_vs_cpu_same_prefix": difference(logits_gpu, same_cnn),
        "apply_trt_vs_cpu_same_taps": {n: difference(pair_gpu[n], arms["prefix_cnn_trt_apply_cpu"][n]) for n in OUTS},
        "three_plans_vs_archived_full_mixed": {n: difference(pair_gpu[n], whole_pair[n]) for n in OUTS},
        "archived_whole_plan_sha256": whole["plan_sha"],
        "arms": {name: tail.quality(pair, reference, truth, baseline) for name, pair in arms.items()},
    }


def preserve(scratch, out):
    keep = sorted(path for path in scratch.rglob("*") if path.is_file() and
                  (path.suffix in (".json", ".log", ".txt") or path.name.startswith("loader.")))
    max_file = min(3 * 1024**2, RECEIPTS_BUDGET // max(len(keep), 1))
    shortened = {}
    for path in keep:
        dst = out / path.relative_to(scratch)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if path.stat().st_size <= max_file:
            shutil.copy2(path, dst)
            continue
        shortened[str(dst.relative_to(out))] = {"size_bytes": path.stat().st_size, "tail_bytes": max_file}
        with path.open("rb") as source, dst.open("wb") as target:
            source.seek(-max_file, 2)
            shutil.copyfileobj(source, target)
    if shortened:
        p.dump(out / "logs-truncated.json", shortened)


def execute(out, receipt, timeout):
    tmp = Path("/tmp")
    p.check(tmp.stat().st_dev != HERE.stat().st_dev and shutil.disk_usage(tmp).free > SCRATCH_BUDGET
            and not out.exists() and out.parent.is_dir() and shutil.disk_usage(out.parent).free > RECEIPTS_BUDGET,
            "espace temporaire et dossier neuf")
    with tempfile.TemporaryDirectory(prefix="kirari-gmflow-prefix-", dir=tmp) as directory:
        scratch = Path(directory)
        out.mkdir()
        try:
            with p.split.gpu_lock(quiet=False):
                p.graphics_preflight(scratch)
                tensors, plan = run_prefix(scratch, Path(receipt["translation_input"]), timeout)
                cnn_inspection = tail.inspect("cnn", V4 / "cnn/layers.json")
                apply_inspection = tail.inspect("apply", V4 / "apply/layers.json")
                cnn_run = scratch / "cnn-infer"
                logits_gpu = tail.infer("cnn", V4 / "cnn", cnn_run, tensors, cnn_inspection)[tail.LOGITS_CNN]
                logits_file = cnn_run / tail.raw_name(tail.LOGITS_CNN, "output", tail.LOGIT_SHAPE)
                final = tail.infer("apply", V4 / "apply", scratch / "apply-infer",
                                   {FLOW: tensors[FLOW], LOGITS: logits_file}, apply_inspection)
                p.check(v4_attestation() == receipt["v4_tail_plans"], "plans v4 inchangés après rejeu")
            p.check(sum(path.stat().st_size for path in scratch.rglob("*") if path.is_file()) < SCRATCH_BUDGET,
                    "budget temporaire du rejeu")
            data = attribute(tensors, logits_gpu, final)
            p.dump(scratch / "decision.json", {
                "scope": "Attribution des trois plans séparés, sans identité avec les taps du plan entier.",
                "case": CASE, "input_sha256": receipt["translation_sha256"],
                "prefix_plan": plan, "v4_tail_plans": receipt["v4_tail_plans"], "byte_exact_effective_inputs": True,
                "tap_sha256": {name: p.sha(path) for name, path in {**tensors, LOGITS: logits_file}.items()},
                "output_sha256": {name: p.mask.arr_sha(item) for name, item in final.items()},
                **data,
            })
        finally:
            preserve(scratch, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run-local-authorized", type=Path, metavar="NEW_FOLDER")
    parser.add_argument("--build-timeout", type=int, default=540)
    args = parser.parse_args()
    p.check(60 <= args.build_timeout <= 900, "borne de construction 60 à 900 s")
    if args.prepare:
        write_preflight()
    receipt = check_preflight()
    if args.run_local_authorized:
        execute(args.run_local_authorized.resolve(), receipt, args.build_timeout)
    else:
        print("Prévol CPU GMFlow préfixe et isolats v4 vérifié.")


if __name__ == "__main__":
    main()
