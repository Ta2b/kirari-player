#!/usr/bin/env python3
"""Compare le graphe original promu, le graphe abaissé et sa conversion NCNN CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/bench/qualite"))
from modeles import pad, rife_input


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def predict(model, inputs):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("Le contrôle doit rester sur le processeur")
    return session.run(["output"], {"input": inputs})[0]


def metrics(ref, actual):
    if ref.shape != actual.shape:
        raise ValueError(f"Formes différentes : {ref.shape}, {actual.shape}")
    error = np.abs(ref.astype(np.float64) - actual)
    finite = bool(np.isfinite(error).all())
    max_abs = float(error.max()) if finite else None
    rmse = float(np.sqrt(np.mean(error**2))) if finite else None
    return {
        "shape": list(ref.shape),
        "valid": finite,
        "bit_identical": bool(np.array_equal(ref.view(np.uint32), actual.view(np.uint32))),
        "max_abs": max_abs,
        "rmse": rmse,
        "p99_abs": float(np.quantile(error, 0.99)) if finite else None,
        "beyond_atol_rtol_1e-4": int(np.count_nonzero(error > (1e-4 + 1e-4 * np.abs(ref))))
        if finite else None,
    }


def load_case(height, width, nia):
    if nia:
        if (height, width) != (1088, 1920):
            raise ValueError("--nia attend la forme réseau 1088 1920")
        source = [nia / name for name in ("A.f16", "C.f16")]
        a, b = [pad(np.fromfile(path, dtype="<f2").reshape(3, 1080, 1920).astype(np.float32))[0]
                for path in source]
        timestep = 0.5
        case = {"name": "nia_ac", "sha256": {path.name: digest(path) for path in source}}
    else:
        rng = np.random.default_rng(20261201)
        a, b = [rng.random((3, height, width), dtype=np.float32) for _ in range(2)]
        timestep = 0.25 if height == 64 else 0.75
        case = {"name": "independent_uniform", "seed": 20261201}
    inputs = rife_input(a, b, timestep, 11)
    case.update(t=timestep, input_sha256=hashlib.sha256(inputs).hexdigest())
    return inputs, case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lifted", type=Path)
    parser.add_argument("lowered", type=Path)
    parser.add_argument("ncnn_program", type=Path)
    parser.add_argument("ncnn_param", type=Path)
    parser.add_argument("ncnn_weights", type=Path)
    parser.add_argument("--shape", nargs=2, type=int, required=True, metavar=("H", "W"))
    parser.add_argument("--nia", type=Path, help="Dossier contenant A.f16 et C.f16 en RGB CHW 1080p")
    args = parser.parse_args()
    height, width = args.shape
    inputs, case = load_case(height, width, args.nia)
    ref = predict(args.lifted, inputs)
    lowered = predict(args.lowered, inputs)
    with tempfile.TemporaryDirectory(prefix="rife-lowering-cpu-") as workdir:
        raw = Path(workdir) / "input.f32"
        output = Path(workdir) / "output.f32"
        inputs.tofile(raw)
        subprocess.run(
            [args.ncnn_program, args.ncnn_param, args.ncnn_weights, str(height), str(width),
             raw, output], check=True,
        )
        actual = np.fromfile(output, dtype=np.float32).reshape(ref.shape)

    ort_result = metrics(ref, lowered)
    ncnn_result = metrics(ref, actual)
    proof = {
        "case": case,
        "onnx_version": onnx.__version__,
        "onnxruntime": ort.__version__,
        "onnxruntime_provider": "CPUExecutionProvider",
        "sha256": {key: digest(getattr(args, key)) for key in
                   ("lifted", "lowered", "ncnn_program", "ncnn_param", "ncnn_weights")},
        "ort_original_vs_lowered": ort_result,
        "ort_original_vs_ncnn": ncnn_result,
    }
    print(json.dumps(proof, indent=2))
    if not ort_result["bit_identical"] or ncnn_result["beyond_atol_rtol_1e-4"] != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
