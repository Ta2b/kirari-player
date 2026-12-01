"""Compare TemporalFix NCNN au modèle livré promu en FP32 sous ONNX Runtime CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

from lower import PROFILE


LIFTED_SOURCE_SHA256 = {
    "s1": "ff461c6a9917f8326e96431c9b29708d08d79f5be747415f121f5074f43e3354",
    "s2": "4c4d7655fa8debe8f21852e8c4aadfae801b7d9470c7eda00676c70f2ec12c10",
    "s3": "775d0e01fa40aec7cc67be4a957cb952fe704ea849771a1354f0d36ea660733c",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reflected_nia(directory):
    receipt = json.loads((directory / "inputs.json").read_text())
    if receipt["shape"] != [1, 3, 1080, 1920] or receipt["dtype"] != "<f2":
        raise ValueError("Format des trois images Nia inattendu")
    frames, pts = [], []
    for row in receipt["frames"]:
        path = directory / row["file"]
        if sha(path) != row["sha256"]:
            raise ValueError(f"Image Nia modifiée : {path}")
        frame = np.fromfile(path, dtype="<f2").astype(np.float32).reshape(3, 540, 2, 960, 2)
        frames.append(frame.mean(axis=(2, 4), dtype=np.float32))
        pts.append(row["pts"])
    if len(frames) != 3 or len(set(pts)) != 3:
        raise ValueError("Triplet Nia incomplet")
    reflected = (2, 1, 0, 1, 2, 1, 0)
    return np.concatenate([frames[i] for i in reflected])[None], [pts[i] for i in reflected]


def metrics(expected, actual):
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Sortie mal formée ou non finie")
    error = np.abs(actual.astype(np.float64) - expected)
    rmse = np.sqrt(np.mean(error**2))
    peak = np.unravel_index(error.argmax(), error.shape)
    return {
        "values": error.size,
        "max": float(error[peak]),
        "max_at_nchw": [int(v) for v in peak],
        "p99": float(np.quantile(error, 0.99)),
        "psnr_db": float(-20 * np.log10(rmse)) if rmse else None,
        "outside_atol_rtol_1e-4": int(np.count_nonzero(error > (1e-4 + 1e-4 * np.abs(expected)))),
    }


def session(path):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])


def check(model, work, runner, cases):
    source, lowered = work / "source-fp32.onnx", work / "lowered.onnx"
    param, weights = work / "repaired.ncnn.param", work / "lowered.ncnn.bin"
    hashes = {path.name: sha(path) for path in (source, lowered, param, weights)}
    if hashes[source.name] != LIFTED_SOURCE_SHA256[model]:
        raise ValueError(f"Empreinte de l'oracle différente pour TemporalFix {model}")
    original_ort = session(source)
    lowered_ort = session(lowered)
    result = {
        "sha256": hashes,
        "cases": {},
    }
    with tempfile.TemporaryDirectory(prefix="tfix-cpu-", dir=work) as temporary:
        path = Path(temporary)
        for label, (data, pts) in cases.items():
            if data.shape != PROFILE or data.dtype != np.float32 or not np.isfinite(data).all():
                raise ValueError(f"Entrée 540×960 FP32 invalide : {label}")
            input_path, output_path = path / "input.f32", path / "output.f32"
            data.tofile(input_path)
            reference, = original_ort.run(None, {"input": data})
            equivalent, = lowered_ort.run(None, {"input": data})
            subprocess.run([runner, param, weights, str(PROFILE[2]), str(PROFILE[3]),
                            input_path, output_path], timeout=120, check=True)
            actual = np.fromfile(output_path, dtype=np.float32).reshape(reference.shape)
            result["cases"][label] = {
                "input_sha256": sha(input_path),
                "pts": pts,
                "lowered_ort_vs_original_ort": metrics(reference, equivalent),
                "ncnn_vs_original_ort": metrics(reference, actual),
                "ncnn_vs_lowered_ort": metrics(equivalent, actual),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("work", type=Path, nargs=3, metavar="S1 S2 S3")
    parser.add_argument("--nia", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = {"uniform_seed_42": (np.random.default_rng(42).random(PROFILE, dtype=np.float32), None)}
    if args.nia:
        cases["nia_triplet_reflected"] = reflected_nia(args.nia)
    report = {
        "shape": PROFILE,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "provider": "CPUExecutionProvider",
        "models": {name: check(name, directory.resolve(), args.runner.resolve(), cases)
                   for name, directory in zip(("s1", "s2", "s3"), args.work, strict=True)},
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return int(any(
        case["ncnn_vs_original_ort"]["outside_atol_rtol_1e-4"]
        for model in report["models"].values() for case in model["cases"].values()
    ))


if __name__ == "__main__":
    raise SystemExit(main())
