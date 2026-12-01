#!/usr/bin/env python3
"""Compare le RGB 4K au warp physique des vraies sorties SPAN des deux images."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[2]
sys.path.insert(0, str(REPORT / "rife-fused-diagnostic"))
from stage_oracle import bilinear
from verify import sha

WIDTH, HEIGHT, PADDED, TOP = 1920, 1080, 1088, 4
OUT_W, OUT_H = 2 * WIDTH, 2 * HEIGHT


def open_tensor(path, shape):
    if path.stat().st_size != int(np.prod(shape)) * 2:
        raise ValueError(f"taille FP16 invalide {path}")
    values = np.memmap(path, dtype="<f2", mode="r", shape=shape)
    if not np.isfinite(values).all():
        raise ValueError(f"valeurs non finies {path}")
    return values


def compare(a, b, flow, mask, result):
    shape = (3, OUT_H, OUT_W)
    a_rgb = open_tensor(a, shape).astype(np.float32)
    b_rgb = open_tensor(b, shape).astype(np.float32)
    run = open_tensor(result, shape)
    motion = open_tensor(flow, (4, PADDED, WIDTH))[:, TOP:TOP+HEIGHT].astype(np.float32)
    weights = open_tensor(mask, (1, PADDED, WIDTH))[:, TOP:TOP+HEIGHT].astype(np.float32)
    if weights.min() < 0 or weights.max() > 1:
        raise ValueError("masque hors [0,1]")

    x = np.arange(OUT_W, dtype=np.float32)[None]
    u = (x + np.float32(0.5)) / np.float32(2) - np.float32(0.5)
    squares = 0.0
    maximum = 0.0
    changed = 0
    for top in range(0, OUT_H, 128):
        end = min(top + 128, OUT_H)
        y = np.arange(top, end, dtype=np.float32)[:, None]
        v = (y + np.float32(0.5)) / np.float32(2) - np.float32(0.5)
        f = bilinear(motion, v, u)
        w = bilinear(weights, v, u)
        aw = bilinear(a_rgb, y + np.float32(2)*f[1], x + np.float32(2)*f[0])
        bw = bilinear(b_rgb, y + np.float32(2)*f[3], x + np.float32(2)*f[2])
        oracle = (aw*w + bw*(np.float32(1)-w)).astype("<f2")
        actual = run[:, top:end]
        residual = actual.astype(np.float32) - oracle.astype(np.float32)
        maximum = max(maximum, float(np.max(np.abs(residual))))
        squares += np.sum(residual * residual, dtype=np.float64)
        changed += int(np.count_nonzero(actual.view("<u2") != oracle.view("<u2")))
    rmse = float(np.sqrt(squares / run.size))
    psnr = float(-20 * np.log10(rmse)) if rmse else None
    return {"scope": "warp physique 4K, vrais RGB SPAN amont, champs mouvement FP16",
            "shape": list(shape), "elements": int(run.size), "max_abs": maximum, "rmse": rmse, "psnr_db_unit": psnr,
            "different_fp16_words": changed, "pass_55db": bool(rmse == 0 or psnr >= 55),
            "sha256": {name: sha(path) for name, path in zip(("a", "b", "flow", "mask", "result"),
                                                            (a, b, flow, mask, result), strict=True)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a", "b", "flow", "mask", "result"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    receipt = compare(args.a, args.b, args.flow, args.mask, args.result)
    text = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(text)
    print(text, end="")
    sys.exit(0 if receipt["pass_55db"] else 1)
