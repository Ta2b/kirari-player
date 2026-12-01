#!/usr/bin/env python3
"""Témoin TensorRT 11.5.0.63 des trois graphes FP16 authentifiés, sans garde FP16 universelle."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent
ROOT = HERE.parents[2]
RUNTIME = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130/runtime-exact"
HEADERS = ROOT / "build/chantier-nvidia/trt-11.5-candidat/TensorRT-11.5.0.63/include"
CUDA = Path("/opt/cuda/targets/x86_64-linux/lib")
sys.path.insert(0, str(COMMON))
import fixture_oracle as shared

CASES = {case["id"]: case for case in json.loads((COMMON / "fixtures.json").read_text())["cases"]}
REFERENCES = {record["id"]: record for record in
              map(json.loads, (COMMON / "reference-cpu.jsonl").read_text().splitlines())}
BUILD_FLAGS = [
    "--device=0", "--skipInference", "--builderOptimizationLevel=3", "--tilingOptimizationLevel=0",
    "--noCompilationCache", "--profilingVerbosity=detailed", "--inputIOFormats=chw", "--outputIOFormats=chw",
    "--memPoolSize=workspace:2048M",
]
LOCKS = [Path("/run/user/1000/kirari-banc-zml-1000.lock"), ROOT / "build/chantier-nvidia/rtx.lock"]
BOUNDS = {"scratch_bytes": 512 * 1024 * 1024, "process_rss_bytes": 6 * 1024**3,
          "log_bytes": 16 * 1024 * 1024, "plan_bytes": 256 * 1024 * 1024,
          "workspace_gpu_mib": 2048}


@contextmanager
def gpu_locks():
    # Les deux mêmes verrous que les campagnes Kirari ; aucune création de verrou alternatif.
    with ExitStack() as stack:
        for path in LOCKS:
            stream = stack.enter_context(path.open("rb"))
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"Verrou GPU occupé : {path}", file=sys.stderr)
                raise SystemExit(75)
        yield


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha_array(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def runtime_attestation():
    files = [RUNTIME / "trtexec", RUNTIME / "libnvinfer.so.11",
             RUNTIME / "libnvonnxparser.so.11", RUNTIME / "libnvinfer_plugin.so.11",
             RUNTIME / "libnvinfer_builder_resource_ptx.so.11.5.0",
             RUNTIME / "libnvinfer_builder_resource_sm89.so.11.5.0",
             RUNTIME / "libnvrtc.so.13", RUNTIME / "libnvrtc-builtins.so.13.5",
             HEADERS / "NvInferRuntime.h", HEADERS / "NvInferVersion.h", CUDA / "libcudart.so.13"]
    return {str(path): {"sha256": sha_file(path), "bytes": path.stat().st_size}
            for path in files}


def contract(case_id):
    case = CASES[case_id]
    model, input_name = shared.authenticate(case)
    ref = REFERENCES[case_id]
    if len(model.graph.output) != 1 or model.graph.output[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT16:
        raise ValueError("le graphe source doit exposer une sortie FP16")
    if (ref["model_sha256"] != case["sha256"] or ref["input_name"] != input_name
            or ref["input_shape"] != case["shape"] or len(ref["outputs_f32"]) != 1):
        raise ValueError("contrat commun modèle/entrée/oracle différent")
    graph_output = model.graph.output[0]
    expected = ref["outputs_f32"][0]
    if graph_output.name != expected["name"]:
        raise ValueError("nom de sortie différent")
    result = {
        "fixture": case_id, "source_path": str(ROOT / case["path"]), "source_sha256": case["sha256"],
        "source_precision": "float16", "input_name": input_name, "input_shape": case["shape"],
        "output_name": expected["name"], "output_shape": expected["shape"],
        "input_sha256_raw_le": ref["input_sha256"], "oracle_output_sha256_raw_le": expected["sha256"],
        "output_shape_metadata_on_source": graph_output.type.tensor_type.HasField("shape"),
        "format": "NCHW linear CHW", "dtype": "float16",
    }
    return case, model, result


def build_argv(case_contract, plan, layers):
    return [str(RUNTIME / "trtexec"), "--onnx=" + case_contract["source_path"], *BUILD_FLAGS,
            "--saveEngine=" + str(plan), "--exportLayerInfo=" + str(layers)]


def env_for_runtime(scratch):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(RUNTIME) + ":" + str(CUDA)
    env.pop("LD_PRELOAD", None)
    env["CUDA_CACHE_DISABLE"] = "1"  # pas de cache de compilation utilisateur partagé
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["TMPDIR"] = str(scratch / "tmp")
    return env


def scratch_path(path):
    path = path.resolve(strict=True)
    if path.parent not in {Path("/dev/shm"), Path("/tmp")} or not path.name.startswith("kirari-portable-trt."):
        raise ValueError("scratch privé TRT requis")
    return path


def save_json(path, value):
    # Chaque preuve est Time/SHA attested: ne pas écraser un résultat existant.
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def preflight():
    contracts = {fixture: contract(fixture)[2] for fixture in CASES}
    saved_help = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130/gmfss-fp32-reference-cold-a/trtexec-help.log"
    help_text = saved_help.read_text()
    if not all(x in help_text for x in ("TensorRT v110500", "[b63]", "--inputIOFormats", "--tilingOptimizationLevel")):
        raise ValueError("aide trtexec 11.5 b63 non attestée")
    return {
        "version": "11.5.0.63", "runtime": runtime_attestation(), "contracts": contracts,
        "builder_flags": BUILD_FLAGS, "timing_cache": "no timingCacheFile; noCompilationCache; CUDA driver cache disabled",
        "bounds": BOUNDS,
        "help_path": str(saved_help), "help_sha256": sha_file(saved_help),
        "existing_plan_reuse": {
            "temporalfix-b2": "aucun reçu strict SHA + CHW + forme + 3/0 identifié",
            "span-c64-b4": "plan baseline existant est HWC8 / builder5 tiling3, donc incompatible",
            "rife425-b4": "aucun reçu strict SHA + CHW + forme + 3/0 identifié",
        },
        "status": "CPU_PREFLIGHT_ONLY_NO_GPU",
    }


def verify_runtime(attestation):
    current = runtime_attestation()
    if current != attestation:
        raise ValueError("runtime/SDK exact TensorRT différent du préflight")
    return current


def allocated_bytes(path):
    return sum(item.stat().st_blocks * 512 for item in path.rglob("*") if item.is_file())


def process_rss(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except FileNotFoundError:
        pass
    return 0


def run_bounded_builder(argv, slot, scratch, log, timeout):
    deadline = time.monotonic() + timeout
    peak_scratch = allocated_bytes(scratch)
    peak_rss = 0
    reason = None
    with log.open("x") as stream:
        child = subprocess.Popen(argv, cwd=slot, env=env_for_runtime(slot), stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        while child.poll() is None:
            peak_scratch = max(peak_scratch, allocated_bytes(scratch))
            peak_rss = max(peak_rss, process_rss(child.pid))
            if time.monotonic() >= deadline:
                reason = "construction timeout"
            elif peak_scratch > BOUNDS["scratch_bytes"]:
                reason = "scratch cap"
            elif peak_rss > BOUNDS["process_rss_bytes"]:
                reason = "RSS cap"
            elif log.stat().st_size > BOUNDS["log_bytes"]:
                reason = "log cap"
            if reason:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
                break
            time.sleep(0.5)
        rc = child.wait()
        if reason:
            stream.write(f"\nKIRARI_ABORT {reason}\n")
    peak_scratch = max(peak_scratch, allocated_bytes(scratch))
    return rc, {"cap_reason": reason, "peak_sampled_scratch_bytes": peak_scratch,
                "peak_sampled_process_rss_bytes": peak_rss, "timeout_seconds": timeout}


def build(args):
    scratch = scratch_path(args.scratch)
    case, model, spec = contract(args.fixture)
    attestation = json.loads(args.manifest.read_text())
    if (attestation["contracts"][args.fixture] != spec or attestation["builder_flags"] != BUILD_FLAGS
            or attestation["bounds"] != BOUNDS):
        raise ValueError("préflight fixture différent")
    runtime = verify_runtime(attestation["runtime"])
    slot = scratch / args.fixture
    slot.mkdir()  # dossier neuf obligatoire
    (slot / "tmp").mkdir()
    plan = slot / "model.plan"
    layers = slot / "builder.layers.json"
    log = HERE / "logs" / f"{scratch.name}.{args.fixture}.build.log"
    argv = build_argv(spec, plan, layers)
    request = {"schema": 1, "contract": spec, "runtime": runtime, "argv": argv,
               "cold": True, "cuda_cache_disabled": True, "locks": list(map(str, LOCKS)),
               "bounds": BOUNDS}
    save_json(slot / "build.request.json", request)
    rc, sampled = run_bounded_builder(argv, slot, scratch, log, args.timeout)
    if (rc or sampled["cap_reason"] or sampled["peak_sampled_scratch_bytes"] > BOUNDS["scratch_bytes"]
            or not plan.is_file() or not layers.is_file()
            or plan.stat().st_size > BOUNDS["plan_bytes"]):
        failure = request | sampled | {"returncode": rc, "status": "BUILD_REFUSED",
                                        "builder_log_path": str(log), "builder_log_sha256": sha_file(log)}
        save_json(slot / "build.error.json", failure)
        save_json(HERE / "logs" / f"{scratch.name}.{args.fixture}.build.error.json", failure)
        raise RuntimeError(f"build TRT refusé ({rc}, {sampled['cap_reason']}), voir {log}")
    raw = log.read_text()
    if "TensorRT v110500" not in raw or "[b63]" not in raw or "&&&& PASSED" not in raw:
        raise RuntimeError("build exact b63 non attesté")
    json.loads(layers.read_text())
    receipt = request | {
        "status": "ENGINE_BUILT_PENDING_GPU_QUALIFICATION", "plan_path": str(plan),
        "plan_sha256": sha_file(plan), "builder_inspector_sha256": sha_file(layers),
        "builder_log_path": str(log), "builder_log_sha256": sha_file(log),
    } | sampled
    save_json(slot / "receipt.json", receipt)
    save_json(HERE / "logs" / f"{scratch.name}.{args.fixture}.build.receipt.json", receipt)
    persistent_layers = HERE / "logs" / f"{scratch.name}.{args.fixture}.builder.layers.json"
    with persistent_layers.open("x") as stream:
        stream.write(layers.read_text())
    print(json.dumps(receipt, indent=2))


def validate_plan(slot, spec, attestation):
    receipt = json.loads((slot / "receipt.json").read_text())
    plan = slot / "model.plan"
    layers = slot / "builder.layers.json"
    if (receipt.get("schema") != 1 or receipt.get("contract") != spec or not receipt.get("cold")
            or receipt.get("locks") != list(map(str, LOCKS))
            or receipt.get("bounds") != BOUNDS
            or receipt.get("runtime") != attestation["runtime"]
            or receipt.get("argv") != build_argv(spec, plan, layers)
            or receipt.get("plan_path") != str(plan) or receipt.get("plan_sha256") != sha_file(plan)
            or receipt.get("builder_inspector_sha256") != sha_file(layers)
            or receipt.get("builder_log_sha256") != sha_file(Path(receipt["builder_log_path"]))):
        raise ValueError("plan non attesté : SHA, source, forme ou route différents")
    return receipt, plan


def make_oracle(case, model, spec):
    half = np.ascontiguousarray(shared.payload(case), dtype="<f2")
    if sha_array(half) != spec["input_sha256_raw_le"]:
        raise ValueError("octets d'entrée communs différents")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    lifted = shared.promote(model)
    sess = ort.InferenceSession(lifted.SerializeToString(), options, providers=["CPUExecutionProvider"])
    if sess.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("oracle non CPU")
    (ref,) = sess.run([spec["output_name"]], {spec["input_name"]: half.astype("<f4")})
    if ref.dtype != np.float32 or list(ref.shape) != spec["output_shape"] or sha_array(ref) != spec["oracle_output_sha256_raw_le"]:
        raise ValueError("oracle indépendant FP32 divergent du manifeste")
    return half, ref


def metrics(candidate, reference):
    if candidate.shape != reference.shape:
        raise ValueError("forme de sortie différente")
    nan_count = int(np.count_nonzero(np.isnan(candidate)))
    inf_count = int(np.count_nonzero(np.isinf(candidate)))
    result = {"nan_count": nan_count, "inf_count": inf_count, "elements": int(candidate.size),
              "finite": nan_count == 0 and inf_count == 0}
    if not result["finite"]:
        return result
    delta = candidate.astype(np.float64) - reference
    np.abs(delta, out=delta)
    worst = float(delta.max(initial=0))
    rmse = float(np.sqrt(np.dot(delta.ravel(), delta.ravel()) / delta.size))
    rank = math.ceil(0.99 * delta.size) - 1
    flat = delta.ravel()
    flat.partition(rank)
    return result | {"max_abs": worst, "rmse": rmse, "p99_abs": float(flat[rank]),
                     "p99_definition": "nearest-rank ceil(0.99*N)-1"}


def timing_guard(policy_path, previous_path, plan_sha, spec):
    if not policy_path or not previous_path:
        raise ValueError("événements CUDA nécessitent une garde modèle explicite et une qualification préalable")
    policy, previous = json.loads(policy_path.read_text()), json.loads(previous_path.read_text())
    if (policy.get("approved_model_specific") is not True or policy.get("fixture") != spec["fixture"]
            or policy.get("source_sha256") != spec["source_sha256"] or policy.get("plan_sha256") != plan_sha
            or previous.get("fixture") != spec["fixture"] or previous.get("plan_sha256") != plan_sha
            or previous.get("input_sha256_raw_le") != spec["input_sha256_raw_le"]
            or previous.get("oracle_output_sha256_raw_le") != spec["oracle_output_sha256_raw_le"]
            or not previous.get("functional_output_finite_and_shaped")):
        raise ValueError("garde modèle/qualification incompatibles")
    limits = policy.get("max_metrics", {})
    if set(limits) != {"max_abs", "rmse", "p99_abs"} or any(
            not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in limits.values()):
        raise ValueError("garde modèle explicite incomplète")
    if any(previous["metrics"][key] > value for key, value in limits.items()):
        raise ValueError("qualification précédente hors garde modèle")
    return policy


def diagnostic_guard(previous_path, plan_sha, spec):
    if not previous_path:
        raise ValueError("diagnostic exige reçu fonctionnel précédent")
    previous = json.loads(previous_path.read_text())
    if (any(previous.get(k) != spec[k] for k in ("fixture", "source_sha256", "input_sha256_raw_le",
                                                     "oracle_output_sha256_raw_le"))
            or previous.get("plan_sha256") != plan_sha
            or previous.get("functional_output_finite_and_shaped") is not True
            or previous["runtime"]["input_format"] != "LINEAR_CHW"
            or previous["runtime"]["output_format"] != "LINEAR_CHW"
            or previous["runtime"]["device"] != "NVIDIA GeForce RTX 4070 Ti"):
        raise ValueError("qualification diagnostique incompatible")
    return previous


def qualify(args):
    scratch = scratch_path(args.scratch)
    case, model, spec = contract(args.fixture)
    attestation = json.loads(args.manifest.read_text())
    if attestation["contracts"][args.fixture] != spec:
        raise ValueError("manifest différent")
    verify_runtime(attestation["runtime"])
    slot = scratch / args.fixture
    receipt, plan = validate_plan(slot, spec, attestation)
    diagnostic = args.diagnostic_timing
    previous = diagnostic_guard(args.previous, receipt["plan_sha256"], spec) if diagnostic else None
    policy = timing_guard(args.quality_policy, args.previous, receipt["plan_sha256"], spec) if args.events_reps and not diagnostic else None
    half, expected = make_oracle(case, model, spec)
    tag = "service-diagnostic" if diagnostic else ("events" if args.events_reps else "qualification")
    layers = HERE / "logs" / f"{scratch.name}.{args.fixture}.{tag}.context.layers.json"
    raw_path = HERE / "logs" / f"{scratch.name}.{args.fixture}.{tag}.runner.stderr"
    target = HERE / "logs" / f"{scratch.name}.{args.fixture}.{tag}.json"
    if any(path.exists() for path in (layers, raw_path, target)):
        raise ValueError("preuves d'exécution déjà existantes ; utiliser un nouveau scratch")
    command = [str(args.runner.resolve(strict=True)), "--require-gpu", "0", "NVIDIA GeForce RTX 4070 Ti",
               str(plan), spec["input_name"], spec["output_name"], *map(str, spec["input_shape"][1:]),
               *map(str, spec["output_shape"][1:]), str(layers), str(args.events_reps)]
    if diagnostic:
        command += [str(args.warmups), str(args.service_reps)]
    result = subprocess.run(command, input=memoryview(half).cast("B"), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env_for_runtime(slot), timeout=args.timeout)
    stderr = result.stderr.decode("utf-8", errors="replace")
    with raw_path.open("x") as stream:
        stream.write(stderr)
    if result.returncode:
        raise RuntimeError(f"runner TRT refusé ({result.returncode}), voir {raw_path}")
    prefix = "KIRARI_TRT_RESULT "
    receipts = [json.loads(line[len(prefix):]) for line in stderr.splitlines() if line.startswith(prefix)]
    if len(receipts) != 1:
        raise RuntimeError("reçu runtime ambigu")
    actual_receipt = receipts[0]
    def expected_strides(shape):
        _, c, h, w = shape
        return [c * h * w, h * w, w, 1]
    wanted = {"trt_version": "11.5.0.63", "runtime_version": 110500, "device": "NVIDIA GeForce RTX 4070 Ti",
              "device_index": 0, "sm": 89, "precision": "fp16", "input_format": "LINEAR_CHW", "output_format": "LINEAR_CHW",
              "input_name": spec["input_name"], "output_name": spec["output_name"],
              "input_shape": spec["input_shape"], "output_shape": spec["output_shape"],
              "input_strides": expected_strides(spec["input_shape"]), "output_strides": expected_strides(spec["output_shape"]),
              "profile_count": 1,
              "explicit_h2d_count": 1, "explicit_d2h_count": 1, "logical_h2d_bytes": half.nbytes,
              "logical_d2h_bytes": expected.size * 2, "inspector_contextual": True}
    if any(actual_receipt.get(k) != v for k, v in wanted.items()) or len(result.stdout) != expected.size * 2:
        raise RuntimeError("contrat runtime/format/shape différent")
    times = actual_receipt.get("cuda_event_ms_resident", [])
    if len(times) != args.events_reps or not all(math.isfinite(v) and v > 0 for v in times):
        raise RuntimeError("événements CUDA incomplets")
    host_times = actual_receipt.get("host_service_ms_resident", [])
    if diagnostic and (actual_receipt.get("warmups") != args.warmups or len(host_times) != args.service_reps
            or not all(math.isfinite(v) and v > 0 for v in host_times)):
        raise RuntimeError("service hôte TRT incomplet")
    json.loads(layers.read_text())
    actual_half = np.frombuffer(result.stdout, dtype="<f2").reshape(expected.shape)
    stats = metrics(actual_half, expected)
    baseline = metrics(expected.astype("<f2"), expected)
    output = spec | {
        "status": "FP16_FUNCTIONAL_ONLY_NO_UNIVERSAL_QUALITY_GUARD" if not policy else "OWNER_MODEL_GUARD",
        "functional_output_finite_and_shaped": stats["finite"], "metrics": stats,
        "fp16_output_rounding_only_oracle_metrics": baseline, "plan_sha256": receipt["plan_sha256"],
        "output_sha256_raw_le": sha_array(actual_half), "runtime": actual_receipt,
        "runner_sha256": sha_file(args.runner), "context_inspector_sha256": sha_file(layers),
        "context_inspector_path": str(layers), "ort_version": ort.__version__,
    }
    if policy:
        output["passes_model_specific_guard"] = stats["finite"] and all(
            stats[key] <= value for key, value in policy["max_metrics"].items())
        output["cuda_event_summary_ms"] = {f"p{q}": float(np.percentile(times, q)) for q in (50, 95, 99)}
    if diagnostic:
        if output["output_sha256_raw_le"] != previous["output_sha256_raw_le"]:
            raise RuntimeError("sortie TRT différente du reçu fonctionnel exact")
        output["diagnostic_timing"] = {"scope": "host enqueueV3 through stream completion; resident input/output",
            "prior_receipt_sha256": sha_file(args.previous), "samples": host_times,
            "summary_ms": {f"p{q}": float(np.percentile(host_times, q)) for q in (50, 95, 99)},
            "gpu_event_samples": times,
            "gpu_event_summary_ms": {f"p{q}": float(np.percentile(times, q)) for q in (50, 95, 99)} if times else None}
    save_json(target, output)
    print(json.dumps(output, indent=2, allow_nan=False))
    return 0 if stats["finite"] and (not policy or output["passes_model_specific_guard"]) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prep = actions.add_parser("preflight")
    prep.add_argument("--output", type=Path)
    for name in ("build", "qualify"):
        action = actions.add_parser(name)
        action.add_argument("--authorized-gpu", action="store_true", required=True)
        action.add_argument("fixture", choices=CASES)
        action.add_argument("--scratch", type=Path, required=True)
        action.add_argument("--manifest", type=Path, default=HERE / "preflight.json")
        action.add_argument("--timeout", type=int, default=300)
    qual = actions.choices["qualify"]
    qual.add_argument("--runner", type=Path, required=True)
    qual.add_argument("--events-reps", type=int, default=0)
    qual.add_argument("--diagnostic-timing", action="store_true")
    qual.add_argument("--service-reps", type=int, default=0)
    qual.add_argument("--warmups", type=int, default=3)
    qual.add_argument("--quality-policy", type=Path)
    qual.add_argument("--previous", type=Path)
    args = parser.parse_args()
    if args.action == "preflight":
        result = preflight()
        if args.output:
            save_json(args.output, result)
        print(json.dumps(result, indent=2))
        return 0
    if not 1 <= args.timeout <= 900:
        parser.error("timeout hors borne")
    with gpu_locks():
        if args.action == "build":
            build(args)
            return 0
        if not 0 <= args.events_reps <= 1000:
            parser.error("répétitions CUDA hors borne")
        if args.diagnostic_timing:
            if args.service_reps != 10 or args.warmups != 3 or args.events_reps not in (0, 10) or args.quality_policy:
                parser.error("diagnostic : 3 warmups, 10 services, 0 ou 10 événements, aucune garde universelle")
        elif args.service_reps:
            parser.error("service descriptif exige --diagnostic-timing")
        return qualify(args)


if __name__ == "__main__":
    raise SystemExit(main())
