"""Contrôle exact de sorties SPAN Vulkan contre l'oracle scalaire authentifié."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def data(path, shape):
    words = np.fromfile(path, dtype="<f2")
    if words.size != int(np.prod(shape, dtype=np.int64)):
        raise ValueError(f"Taille de sortie invalide : {path}")
    return words.reshape(shape)


def ordinal(words):
    unsigned = words.view("<u2").astype(np.int32)
    return np.where(unsigned & 0x8000, 0x8000 - (unsigned & 0x7fff), 0x8000 + unsigned)


def metrics(output, expected):
    different = output.view("<u2") != expected.view("<u2")
    finite = bool(np.isfinite(output).all() and np.isfinite(expected).all())
    result = {"words": output.size, "different_words": int(different.sum()), "finite": finite}
    if finite:
        absolute = np.abs(output.astype(np.float64) - expected)
        ulps = np.abs(ordinal(output) - ordinal(expected))
        rms = float(np.sqrt(np.mean(np.square(absolute))))
        result.update(max_abs=float(np.max(absolute)), p99_abs=float(np.quantile(absolute, .99)),
                      rms=rms, max_fp16_ulp=int(np.max(ulps)))
    return result


def compare(case, fixtures, outputs, cuda):
    name = case["case"]
    path = fixtures / name
    width, height, start, end, masked = struct.unpack("<5I", (path / "params.bin").read_bytes())
    if [width, height, start, end, masked] != case["params"]:
        raise ValueError(f"Paramètres différents : {name}")
    shape = (height, width, 64)
    expected = data(path / "expected.f16", shape)
    if hashlib.sha256(expected.tobytes()).hexdigest() != case["output_sha256"]:
        raise ValueError(f"Oracle différent : {name}")
    output = data(outputs / f"{name}.f16", shape)
    initial = data(path / "stem.f16", shape)
    active = np.zeros(shape[:2], dtype=bool)
    active[start:end or height] = True
    if masked:
        tiles = (np.arange(height)[:, None] // 8) * ((width + 31) // 32) + np.arange(width)[None, :] // 32
        mask = np.fromfile(path / "mask.u32", dtype="<u4")
        active &= (mask[tiles // 32] >> (tiles % 32)) & 1 != 0
    untouched = np.array_equal(output[~active].view("<u2"), initial[~active].view("<u2"))
    result = {"case": name, "vulkan_vs_scalar": metrics(output, expected),
              "outside_active_unchanged": bool(untouched)}
    if cuda:
        native = data(cuda / f"{name}.f16", shape)
        result["cuda_vs_scalar"] = metrics(native, expected)
        result["vulkan_vs_cuda"] = metrics(output, native)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--cuda", type=Path)
    args = parser.parse_args()
    cpu = json.loads((args.fixtures / "results.json").read_text())
    cases = [compare(row, args.fixtures, args.outputs, args.cuda) for row in cpu["cases"]]
    green = all(row["outside_active_unchanged"] and row["vulkan_vs_scalar"]["finite"] and
                row["vulkan_vs_scalar"]["different_words"] == 0 for row in cases)
    with args.report.open("x") as stream:
        json.dump({"scalar_exact": green, "cases": cases}, stream, indent=2)
        stream.write("\n")
    return int(not green)


if __name__ == "__main__":
    raise SystemExit(main())
