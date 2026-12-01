"""Compare les rejeux GPU Slang au témoin CPU ou à l'oracle SPAN FP32 archivé."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path, dtype, n):
    if path.stat().st_size != np.dtype(dtype).itemsize * n:
        raise ValueError(f"Taille différente : {path}")
    values = np.memmap(path, dtype=dtype, mode="r")
    if not np.isfinite(values).all():
        raise ValueError(f"Valeur non finie : {path}")
    return values


def compare(actual, expected):
    delta = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
    mse = float(np.mean(delta ** 2, dtype=np.float64))
    return {"words": actual.size, "different_values": int(np.count_nonzero(delta)),
            "max_abs": float(delta.max()), "p99_abs": float(np.quantile(delta, .99)),
            "mae": float(np.mean(delta, dtype=np.float64)), "psnr_db_peak_1": float(-10 * np.log10(mse)) if mse else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--gpu-unbanded", type=Path)
    parser.add_argument("--capture", type=Path, help="Paquet NCHW utilisé pour comparer à l'oracle 4K.")
    args = parser.parse_args()
    output = {"gpu_sha256": sha(args.gpu), "reference_sha256": sha(args.reference)}
    if args.capture:
        package = json.loads((args.capture / "manifest.json").read_text())
        if package["input_capture_layout"] != "NCHW FP32 [1,3,1080,1920]" or output["reference_sha256"] != (
            "88ecdbfe08b1eb8018de391dd3ffe3f4af329c6281de79f576d8f34a33e0835c"
        ):
            raise ValueError("Origine ou disposition du témoin 4K différente")
        input_path = args.capture / "captured/input.f16"
        if sha(input_path) != package["profiles"]["captured"]["input_sha256"]:
            raise ValueError("Entrée de capture modifiée")
        output["capture_input_sha256"] = sha(input_path)
        output["capture_manifest_sha256"] = sha(args.capture / "manifest.json")
        n, dtype = 3 * 2160 * 3840, "<f4"
    else:
        n, dtype = 3 * 4 * 9 * 4 * 257, "<f2"
    actual = read(args.gpu, "<f2", n)
    expected = read(args.reference, dtype, n)
    output["versus_reference"] = compare(actual, expected)
    if dtype == "<f2":
        output["versus_reference"]["different_fp16_words"] = int(np.count_nonzero(
            actual.view("<u2") != expected.view("<u2")))
    if args.gpu_unbanded:
        unbanded = read(args.gpu_unbanded, "<f2", n)
        mismatched = int(np.count_nonzero(actual.view("<u2") != unbanded.view("<u2")))
        output["banded_unbanded_different_words"] = mismatched
        output["unbanded_sha256"] = sha(args.gpu_unbanded)
        if mismatched:
            raise ValueError(f"Les sorties Vulkan en bandes diffèrent : {mismatched} mots")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
