#!/usr/bin/env python3
"""Compare l’effet des seuls écarts de mouvement B4 avec le même warp CPU."""

import argparse
import json
from pathlib import Path
import runpy
import sys

import numpy as np


COMMON = runpy.run_path(str(Path(__file__).resolve().parents[1] / "motion-fixture.py"))
sys.path.insert(0, str(COMMON["DIAGNOSTIC"]))

import mixed_motion_cpu as cpu
import stage_oracle as stage


def load_outputs(directory, prefix):
    motion = []
    receipts = {}
    for field, shape in COMMON["FIELDS"].items():
        path = directory / f"{prefix}{field}.f16"
        data = COMMON["read_binary"](path, "<f2", shape).astype(np.float32)
        if not np.isfinite(data).all():
            raise ValueError(f"Tenseur de mouvement non fini : {path}")
        receipts[field] = COMMON["digest"](path)
        motion.append(data)
    return motion, receipts


def compare(pair, cuda, slang):
    height, width = COMMON["H"], COMMON["W"]
    crop = COMMON["CROP"]
    pair_sha = COMMON["digest"](pair)
    if pair_sha != COMMON["BOTH_SHA"]:
        raise ValueError("Paire Nia différente")
    source = COMMON["read_binary"](pair, "<f2", (11, height, width)).astype(np.float32)
    native, native_receipts = load_outputs(cuda, "expected-")
    portable, portable_receipts = load_outputs(slang, "")
    report = {
        "pair_sha256": pair_sha,
        "cuda_motion_sha256": native_receipts,
        "slang_motion_sha256": portable_receipts,
        "sampling": "même warp CPU, x2 par duplication des pixels source",
        "cases": {},
    }
    for scale in (1, 2):
        size = (crop.start, crop.stop - crop.start, width, scale)
        reference = cpu.physical_warp(source, *native, *size)
        result = cpu.physical_warp(source, *portable, *size)
        fp32 = stage.metric(result, reference)
        reference16, result16 = reference.astype("<f2"), result.astype("<f2")
        fp16 = stage.metric(result16, reference16)
        fp16["different_words"] = int(np.count_nonzero(result16.view("<u2") != reference16.view("<u2")))
        report["cases"][f"x{scale}"] = {"fp32": fp32, "fp16": fp16}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, default=COMMON["FIXTURE"] / "both.f16")
    parser.add_argument("--cuda", required=True, type=Path)
    parser.add_argument("--slang", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = compare(args.pair, args.cuda, args.slang)
    with args.out.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    for scale, row in report["cases"].items():
        print(f"{scale} PSNR unité FP32 {row['fp32']['db_unit']} dB, "
              f"FP16 {row['fp16']['db_unit']} dB, {row['fp16']['different_words']} mots FP16 différents")
