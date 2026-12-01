"""Contrôle CPU IREE llvm-cpu vs le modèle ONNX FP32, sans données lourdes sur disque."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from graphs import HERE, sha
from run_iree import unpack

sys.path.insert(0, str(HERE.parent))
from fixture_oracle import authenticate, digest, payload, promote


def measure(actual, reference):
    if actual.shape != reference.shape or actual.dtype != np.float16:
        raise ValueError(f"ABI sortie différente : {actual.shape}, {actual.dtype}")
    if not np.isfinite(reference).all() or not np.isfinite(actual).all():
        raise ValueError("sortie non finie")
    error = np.abs(actual.astype(np.float32) - reference)
    max_error = float(error.max())
    return {"shape": list(actual.shape), "type": str(actual.dtype),
            "max_abs": max_error, "mae": float(np.mean(error, dtype=np.float64)),
            "p99_abs": float(np.quantile(error, 0.99)),
            "rms": float(np.sqrt(np.mean(np.square(error), dtype=np.float64))),
            "exact_after_reference_rounding_fraction": float(np.mean(actual == reference.astype(np.float16))),
            "sha256_output_f16": digest(memoryview(np.ascontiguousarray(actual)).cast("B")),
            "sha256_oracle_f32": digest(memoryview(np.ascontiguousarray(reference)).cast("B"))}


def main():
    cases = json.loads((HERE.parent / "fixtures.json").read_text())["cases"]
    key_to_id = dict(temporalfix="temporalfix-b2", span="span-c64-b4", rife="rife425-b4")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graphs", nargs="+", choices=key_to_id)
    args = p.parse_args()
    prefix = HERE / ".tools" / "unpacked"
    unpack("runtime", prefix)
    sys.path.insert(0, str(prefix))
    import iree.runtime as runtime

    out = HERE / "artifacts"
    report_path = out / "iree-cpu-parity.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    try:
        for name in args.graphs:
            case = next(c for c in cases if c["id"] == key_to_id[name])
            model, input_name = authenticate(case)
            values = payload(case)
            vmfb = out / f"{name}-llvm-cpu.vmfb"
            module = runtime.load_vm_flatbuffer_file(str(vmfb), driver="local-sync")
            call = module[model.graph.name]
            actual = call(values).to_host()
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            oracle = ort.InferenceSession(promote(model).SerializeToString(), options,
                                         providers=["CPUExecutionProvider"])
            if oracle.get_providers() != ["CPUExecutionProvider"]:
                raise ValueError("oracle non CPU")
            [reference] = oracle.run(None, {input_name: values.astype(np.float32)})
            stats = measure(actual, reference)
            report[name] = {"status": "cpu-only-no-threshold-imposed", "device": "local-sync",
                            "oracle_provider": oracle.get_providers()[0], "module_sha256": sha(vmfb),
                            "input_sha256": digest(memoryview(values).cast("B")), "difference": stats}
            print(name, json.dumps(report[name]), flush=True)
    finally:
        report_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
