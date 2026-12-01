#!/usr/bin/env python3
"""Compile les signatures Conv neutralisées avec Slang et vérifie leur Linalg MLIR."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from vertical_parity import ROOT, digest, require


HERE = Path(__file__).resolve().parent
SLANG = ROOT / "build/rd-slang/usr/bin/slangc"
MLIR = ROOT / "build/chantier-nvidia/portable-toolchains-v1/llvm23/bin/mlir-opt"


def lower_mlir(cin, cout, k):
    h, w = 9, 67
    pad = k // 2
    x = f"tensor<1x{h}x{w}x{cin}xf16>"
    xp = f"tensor<1x{h + pad * 2}x{w + pad * 2}x{cin}xf16>"
    weights = f"tensor<{k}x{k}x{cin}x{cout}xf16>"
    bias = f"tensor<{cout}xf32>"
    y = f"tensor<1x{h}x{w}x{cout}xf32>"
    padded = ""
    input_var = "%x"
    if pad:
        padded = f"""    %zero = arith.constant 0.0 : f16
    %padded = tensor.pad %x low[0, {pad}, {pad}, 0] high[0, {pad}, {pad}, 0] {{
    ^bb0(%n: index, %h: index, %w: index, %c: index):
      tensor.yield %zero : f16
    }} : {x} to {xp}
"""
        input_var = "%padded"
    return f"""module {{
  func.func @conv_{cin}_{cout}_{k}(%x : {x}, %weights : {weights}, %bias : {bias}) -> {y} {{
{padded}    %zero_f32 = arith.constant 0.0 : f32
    %init = tensor.empty() : {y}
    %zeros = linalg.fill ins(%zero_f32 : f32) outs(%init : {y}) -> {y}
    %conv = linalg.conv_2d_nhwc_hwcf {{strides = dense<1> : tensor<2xi64>, dilations = dense<1> : tensor<2xi64>}}
        ins({input_var}, %weights : {xp}, {weights}) outs(%zeros : {y}) -> {y}
    %result = linalg.generic {{indexing_maps = [affine_map<(n,h,w,c)->(n,h,w,c)>, affine_map<(n,h,w,c)->(c)>,
        affine_map<(n,h,w,c)->(n,h,w,c)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}}
        ins(%conv, %bias : {y}, {bias}) outs(%init : {y}) {{
    ^bb0(%sum: f32, %b: f32, %unused: f32):
      %value = arith.addf %sum, %b : f32
      linalg.yield %value : f32
    }} -> {y}
    return %result : {y}
  }}
}}
"""


def invoke(command, log):
    result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    log.write_text(result.stdout + result.stderr)
    require(result.returncode == 0, f"échec {command[0]}, voir {log}")


def compile_all(inventory, directory):
    directory.mkdir(parents=True, exist_ok=True)
    ir = json.loads(inventory.read_text())
    receipt = {"inventory_sha256": digest(inventory), "occurrences": ir["totals"]["occurrences"], "modules": {}}
    for geometry, occurrences in ir["totals"]["geometry_counts"].items():
        cin, cout, kh, kw = map(int, geometry.split("x"))
        require(kh == kw and kh in (1, 3), geometry)
        case = directory / geometry
        case.mkdir(exist_ok=True)
        spv = case / "conv.spv"
        invoke([SLANG, HERE / "conv_direct.slang", "-entry", "main", "-stage", "compute", "-target", "spirv",
                "-profile", "spirv_1_5", "-O2", f"-DINPUT_CHANNELS={cin}", f"-DOUTPUT_CHANNELS={cout}",
                f"-DKERNEL_SIZE={kh}", "-o", spv], case / "slang.log")
        invoke([shutil.which("spirv-val"), "--target-env", "vulkan1.3", spv], case / "slang-val.log")

        source = case / "conv.mlir"
        verified = case / "conv-verified.mlir"
        loops = case / "conv-loops.mlir"
        source.write_text(lower_mlir(cin, cout, kh))
        invoke([MLIR, source, "--verify-each", "--canonicalize", "-o", verified], case / "mlir.log")
        invoke([MLIR, source, "--verify-each", "--one-shot-bufferize=bufferize-function-boundaries",
                "--convert-linalg-to-loops", "--canonicalize", "-o", loops], case / "mlir-loops.log")
        ir_loops = loops.read_text()
        require("scf.for" in ir_loops and "arith.extf" in ir_loops and "linalg." not in ir_loops, geometry)
        receipt["modules"][geometry] = {"occurrences": occurrences, "slang_spirv_sha256": digest(spv),
                                        "mlir_linalg_verified_sha256": digest(verified),
                                        "mlir_bufferized_loops_sha256": digest(loops),
                                        "mlir_weight_layout": "HWCF = transpose(OIHW, (2,3,1,0))",
                                        "mlir_shape_nhwc": [1, 9, 67, cin]}
    (directory / "compile-controls.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Slang SPIR-V et MLIR Linalg : {len(receipt['modules'])} signatures, {receipt['occurrences']} nœuds référencés")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    compile_all(args.inventory, args.directory)
