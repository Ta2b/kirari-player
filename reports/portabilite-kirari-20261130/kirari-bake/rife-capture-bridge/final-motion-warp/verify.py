#!/usr/bin/env python3
"""Compare les sorties RGB GPU à l'oracle physique sur les mêmes flot et masque."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


REPORT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPORT / "rife-fused-diagnostic"))
from mixed_motion_cpu import physical_warp

HEIGHT, WIDTH, TOP, ACTIVE = 1088, 1920, 4, 1080
NIA = "31d9093da3c9696c53942f65540cea85e937ea83070bba6bb087874a48607cc7"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor(path, shape):
    if path.stat().st_size != int(np.prod(shape)) * 2:
        raise ValueError(f"taille FP16 invalide {path}")
    data = np.memmap(path, dtype="<f2", mode="r", shape=shape)
    if not np.isfinite(data).all():
        raise ValueError(f"valeurs non finies {path}")
    return data


def metrics(got, expected):
    actual = got.astype(np.float32)
    got_bits = got.view("<u2").astype(np.int32)
    expected_bits = expected.astype("<f2").view("<u2").astype(np.int32)
    # Les deux zéros binaires représentent la même valeur de l'oracle.
    got_bits[got_bits == 0x8000] = 0
    expected_bits[expected_bits == 0x8000] = 0
    ulps = np.abs(got_bits - expected_bits)
    delta = actual - expected
    rmse = float(np.sqrt(np.mean(delta * delta, dtype=np.float64)))
    return {"shape": list(got.shape), "elements": int(got.size), "different_fp16_words": int(np.count_nonzero(ulps)),
            "max_fp16_ulp": int(ulps.max()), "over_one_ulp": int(np.count_nonzero(ulps > 1)),
            "max_abs": float(np.abs(delta).max()), "rmse": rmse,
            "psnr_db_unit": float(-20 * np.log10(rmse)) if rmse else None,
            "pass": bool(np.all(ulps <= 1))}


def verify(pair, flow, mask, outputs):
    if sha(pair) != NIA:
        raise ValueError("la paire ne correspond pas à Nia both.f16")
    source = tensor(pair, (11, HEIGHT, WIDTH)).astype(np.float32)
    vector = tensor(flow, (4, HEIGHT, WIDTH)).astype(np.float32)
    weight = tensor(mask, (1, HEIGHT, WIDTH)).astype(np.float32)
    if weight.min() < 0 or weight.max() > 1:
        raise ValueError("masque hors [0,1]")
    result = {"scope": "Slang vs oracle physique indépendant sur exactement les mêmes sorties mouvement FP16",
              "pair_sha256": NIA, "flow_sha256": sha(flow), "mask_sha256": sha(mask), "scales": {}}
    for scale, output in enumerate(outputs, 1):
        got = tensor(output, (3, ACTIVE * scale, WIDTH * scale))
        if got.min() < 0 or got.max() > 1:
            raise ValueError("sortie RGB hors [0,1]")
        reference = physical_warp(source, vector, weight, TOP, ACTIVE, WIDTH, scale=scale, store_half=True)
        result["scales"][str(scale)] = {**metrics(got, reference), "output_sha256": sha(output)}
    result["pass"] = all(row["pass"] for row in result["scales"].values())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pair", "flow", "mask", "warp1", "warp2"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    receipt = verify(args.pair, args.flow, args.mask, (args.warp1, args.warp2))
    text = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(text)
    print(text, end="")
    sys.exit(0 if receipt["pass"] else 1)
