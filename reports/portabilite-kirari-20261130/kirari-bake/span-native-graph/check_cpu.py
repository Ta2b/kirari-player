"""Vérifie la composition des vraies briques Slang en bandes et par couche entière."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/bench/qualite"))
from fp32 import promote


def read_plan(path):
    magic, shape, *lines = path.read_text().splitlines()
    w, h, band, count = map(int, shape.split())
    if magic != "KIRARI_SPAN_V1" or int(count) != len(lines):
        raise ValueError("Invalid graph header")
    calls = []
    for line in lines:
        idx, op, block, first, last, target, *reads = line.split()
        if int(idx) != len(calls):
            raise ValueError("Invalid graph node order")
        calls.append((op, int(block), int(first), int(last), target, reads))
    return (w, h, band), calls


def link(src, dest):
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    dest.symlink_to(src.resolve())


def run(package, ingredients, profile, output):
    dimensions, calls = read_plan(package / profile / "graph.txt")
    w, h, band = dimensions
    if w >= 100 or h >= 541:
        raise ValueError("Le rejeu CPU est borné au profil de contrôle")
    n = w * h
    output.mkdir(parents=True, exist_ok=True)
    buffers = {name: np.full(n * (48 if name == "rgb" else 64), 0xE364, dtype="<u2").tobytes()
               for name in ("S0", "K1", "X0", "X1", "T1", "T2", "rgb")}
    weights = package / "weights"
    with tempfile.TemporaryDirectory(prefix="span-cpu-", dir=output) as temp:
        stage = Path(temp)
        link(weights / "mask.u32", stage / "mask.u32")
        for op, block, first, last, target, reads in calls:
            size = struct.pack("<5I", w, h, first, last, 0)
            if op == "pixel":
                size += struct.pack("<3I", 4 * w, 4 * h, 0)
            (stage / "params.bin").write_bytes(size)
            if (stage / "stem.f16").is_symlink():
                (stage / "stem.f16").unlink()
            (stage / ("seed-planar.f16" if op == "pixel" else "seed.f16")).write_bytes(buffers[target])
            if op == "conv_1":
                variant, kernel = "stem", "stem"
                link(package / profile / "input.f16", stage / "rgb.f16")
            elif op in ("c1_relu", "c2_relu"):
                variant, kernel = "relu", op[:2] + f"-{block}"
                (stage / "stem.f16").write_bytes(buffers[reads[0]])
            elif op == "c3_gate":
                variant, kernel = "gate", f"c3-{block}"
                (stage / "stem.f16").write_bytes(buffers[reads[0]])
                (stage / "skip.f16").write_bytes(buffers[reads[1]])
                link(weights / f"attention-{block}.u32", stage / "attention-weights.u32")
                link(weights / f"attention-{block}.f32", stage / "attention-bias.f32")
            elif op == "c3_gate_cat":
                variant, kernel = "gate-cat", "gate-cat"
                for resource, file in zip(reads, ("c2", "skip", "stem", "first_gate", "last_relu"), strict=True):
                    (stage / f"{file}.f16").write_bytes(buffers[resource])
            elif op == "pixel":
                variant, kernel = "pixel/planar", "pixel"
                (stage / "stem.f16").write_bytes(buffers[reads[0]])
            else:
                raise ValueError(op)
            suffix = "f16" if op == "c3_gate_cat" else "u32"
            link(weights / f"{kernel}.{suffix}", stage / f"weights.{suffix}")
            link(weights / f"{kernel}.f32", stage / "bias.f32")
            result = stage / "actual.bin"
            subprocess.run([ingredients / variant / "replay_cpu", stage, result], check=True)
            data = result.read_bytes()
            if len(data) != len(buffers[target]):
                raise ValueError(f"Taille du résultat de {target}")
            buffers[target] = data
    (output / (profile + ".f16")).write_bytes(buffers["rgb"])
    (output / (profile + "-s0.f16")).write_bytes(buffers["S0"])
    return dimensions, len(calls), buffers["S0"], buffers["rgb"]


def onnx_accuracy(model_path, path, output, w, h):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(promote(onnx.load(model_path)).SerializeToString(), opts, providers=["CPUExecutionProvider"])
    x = np.fromfile(path, dtype="<f2").reshape(1, 3, 2 * h, 2 * w).astype(np.float32)
    y, = sess.run(None, {sess.get_inputs()[0].name: x})
    actual = np.frombuffer(output, dtype="<f2").reshape(y.shape).astype(np.float64)
    if not np.isfinite(actual).all() or not np.isfinite(y).all():
        raise ValueError("RGB hors domaine fini")
    errors = np.abs(actual - y)
    mse = float(np.mean(errors ** 2))
    return {"fp32_onnx_max_abs": float(errors.max()), "fp32_onnx_p99_abs": float(np.quantile(errors, .99)),
            "fp32_onnx_psnr_db_peak_1": float(-10 * np.log10(mse)) if mse else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "ingredients", "model", "output"):
        parser.add_argument(name, type=Path)
    p = parser.parse_args()
    (w, h, band), count, s0, rgb = run(p.package, p.ingredients, "small", p.output)
    _, whole_count, whole_s0, whole_rgb = run(p.package, p.ingredients, "small-unbanded", p.output)
    if rgb != whole_rgb or s0 != whole_s0:
        raise ValueError("Le calcul par bandes diverge du témoin pleine hauteur")
    result = {"scope": "composition CPU C++ généré depuis les shaders Slang, poids authentiques",
              "width": w, "height": h, "band": band, "banded_dispatches": count,
              "unbanded_dispatches": whole_count, "compare_s0_words": len(s0) // 2, "compare_rgb_words": len(rgb) // 2,
              "banded_unbanded_different": 0, "rgb_sha256": hashlib.sha256(rgb).hexdigest(),
              "s0_sha256": hashlib.sha256(s0).hexdigest(),
              **onnx_accuracy(p.model, p.package / "small" / "input.f16", rgb, w, h)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
