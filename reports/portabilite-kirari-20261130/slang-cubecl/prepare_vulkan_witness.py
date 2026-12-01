#!/usr/bin/env python3
"""Prépare le témoin Conv FP32 GLSL actuellement utilisé par Kirari pour HWC16 960×540."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

import perf_fixture

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", type=Path)
    parser.add_argument("pack", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.fixture/"manifest.json").read_text())
    assert meta["shape"] == [540, 960, 16]
    for name, digest in meta["sha256"].items():
        assert perf_fixture.sha(args.fixture/name) == digest
    args.pack.mkdir(exist_ok=False)
    raw = np.memmap(args.fixture/"input.f32", dtype="<f4", mode="r")

    def section(name):
        a, n = meta["layout"][name]
        return raw[a:a+n]

    section("image").tofile(args.pack/"x.f32")
    section("bias").tofile(args.pack/"bias.f32")
    # net_conv.glsl QUADS=4 : [KY][KX][CIN][COUT], vec4 de quatre COUT successifs.
    oihw = section("weights").reshape(16, 16, 3, 3)
    packed = np.ascontiguousarray(oihw.transpose(2, 3, 1, 0))
    np.testing.assert_array_equal(packed.transpose(3,2,0,1), oihw)
    packed.tofile(args.pack/"weights.f32")
    base = ROOT/"perf-witnesses/net_conv.spv"
    constants = {0:0,1:0,2:0,3:1,4:1,5:1,6:16,7:16,8:16,9:1,10:16,
                 11:540,12:960,13:16,14:540,15:960,16:3,17:3,18:1,19:1,20:1,
                 21:1,22:1,23:1,24:1,25:0,29:0,30:4,33:0,34:0,37:1}
    for wg in (64, 128):
        for pix in (1, 2, 4):
            spec = {**constants, 31:wg, 32:pix}
            dst = args.pack/f"net_conv_540p_q4_wg{wg}_pix{pix}.spv"
            subprocess.run(["spirv-opt", "--set-spec-const-default-value", " ".join(f"{k}:{v}" for k,v in spec.items()),
                            "--freeze-spec-const", "--fold-spec-const-op-composite", str(base), "-o", str(dst)], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.2", str(dst)], check=True)
    receipt = {"fixture_sha256": perf_fixture.sha(args.fixture/"manifest.json"),
               "source_spirv_sha256": perf_fixture.sha(base), "files": {p.name: perf_fixture.sha(p) for p in sorted(args.pack.iterdir())},
               "layout": "HWC16 f32; poids [KY,KX,CIN,COUT] statiquement prérangés, aucun reformat d'activation"}
    (args.pack/"manifest.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
