#!/usr/bin/env python3
"""Abaisse une convolution SPAN C64 fixe en tuile MLIR de quatre pixels par deux sorties."""

import argparse
import importlib.util
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
PORT = HERE.parents[1] / "port-chaine-nvidia"
CORPUS = PORT / "span/mlir_conv_corpus.py"
RECEIPT = PORT / "shaders-convolution-v2/receipt.json"
EXACT = "onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx:graph/42"
SHAPE = (1, 64, 540, 960, 64, 540, 960, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1)
X_TILE, C_TILE = 4, 2
VECTOR = "vector<4xf32>"
HALVES = "vector<4xf16>"
BOOLS = "vector<4xi1>"

spec = importlib.util.spec_from_file_location("mlir_conv_corpus", CORPUS)
scalar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scalar)


class Source:
    def __init__(self):
        self.lines = []
        self.level = 3
        self.names = 0

    def emit(self, line):
        self.lines.append(self.level * "  " + line)

    def value(self, expression):
        name = f"%v{self.names}"
        self.names += 1
        self.emit(f"{name} = {expression}")
        return name

    def integer(self, op, a, b):
        return self.value(f"arith.{op} {a}, {b} : index")

    def index(self, value):
        return self.value(f"arith.constant {value} : index")

    def compare(self, condition, a, b):
        return self.value(f"arith.cmpi {condition}, {a}, {b} : index")

    def both(self, a, b):
        return self.value(f"arith.andi {a}, {b} : i1")

    def load(self, binding, index):
        return self.value(f"memref.load %{binding}[{index}] : !{binding}")

    def compose(self, values, element_type):
        types = ", ".join([element_type] * len(values))
        return self.value(f"spirv.CompositeConstruct {', '.join(values)} : ({types}) -> vector<{len(values)}x{element_type}>")

    def float32(self, value, vector=False):
        before, after = (HALVES, VECTOR) if vector else ("f16", "f32")
        return self.value(f"arith.extf {value} : {before} to {after}")

    def add(self, a, b):
        return self.value(f"arith.addf {a}, {b} : {VECTOR}")

    def mul(self, a, b):
        return self.value(f"arith.mulf {a}, {b} : {VECTOR}")

    def next_branch(self):
        self.level -= 1
        self.emit("} else {")
        self.level += 1

    def close(self):
        self.level -= 1
        self.emit("}")


def generate(bindings, vce):
    _, ci, h, w, co, _, _, _, _, *_ = SHAPE
    s = Source()
    xbase = s.value("gpu.global_id x")
    y = s.value("gpu.global_id y")
    z = s.value("gpu.block_id z")
    x = s.integer("muli", xbase, s.index(X_TILE))
    cout0 = s.integer("muli", z, s.index(C_TILE))
    couts = [cout0, s.integer("addi", cout0, s.index(1))]
    lane_x = [s.integer("addi", x, s.index(lane)) for lane in range(X_TILE)]
    valid = s.both(s.compare("ult", x, s.index(w)), s.compare("ult", y, s.index(h)))
    s.emit(f"scf.if {valid} {{")
    s.level += 1
    # Toutes les adresses des neuf prises sont valides dans la tuile intérieure.
    right = s.integer("addi", x, s.index(X_TILE))
    x_inner = s.both(s.compare("ugt", x, s.index(0)), s.compare("ult", right, s.index(w)))
    y_inner = s.both(s.compare("ugt", y, s.index(0)), s.compare("ult", y, s.index(h - 1)))
    interior = s.both(x_inner, y_inner)
    zero = s.value("arith.constant dense<0.0> : vector<4xf32>")
    half_zero = s.value("arith.constant 0.0 : f16")
    weights = [s.integer("muli", out, s.index(ci * 9)) for out in couts]
    zero_index, end, one = s.index(0), s.index(ci), s.index(1)
    s.emit(f"%outputs:2 = scf.if {interior} -> ({VECTOR}, {VECTOR}) {{")
    s.level += 1

    def channel_loop(edge):
        s.emit(f"%sum:2 = scf.for %ci = {zero_index} to {end} step {one}"
               f" iter_args(%acc0 = {zero}, %acc1 = {zero}) -> ({VECTOR}, {VECTOR}) {{")
        s.level += 1
        channel_base = s.integer("muli", "%ci", s.index(h * w))
        weight_ci = s.integer("muli", "%ci", s.index(9))
        weight_offsets = [s.integer("addi", weight, weight_ci) for weight in weights]
        previous = ["%acc0", "%acc1"]
        # La boucle du témoin énumère 9*ci + 3*ky + kx. On déroule cette même série.
        for ky in range(3):
            sy = s.integer("addi", y, s.index(ky - 1))
            row = s.integer("addi", channel_base, s.integer("muli", sy, s.index(w)))
            for kx in range(3):
                values, masks = [], []
                for out_x in lane_x:
                    sx = s.integer("addi", out_x, s.index(kx - 1))
                    idx = s.integer("addi", row, sx)
                    if edge:
                        inside = s.both(s.compare("ult", sy, s.index(h)), s.compare("ult", sx, s.index(w)))
                        masks.append(inside)
                        src = s.value(f"scf.if {inside} -> f16 {{")
                        s.level += 1
                        s.emit(f"scf.yield {s.load('x', idx)} : f16")
                        s.next_branch()
                        s.emit(f"scf.yield {half_zero} : f16")
                        s.close()
                    else:
                        src = s.load("x", idx)
                    values.append(src)
                activation = s.float32(s.compose(values, "f16"), vector=True)
                valid_lanes = s.compose(masks, "i1") if edge else None
                tap = s.index(ky * 3 + kx)
                for out, weight_offset in enumerate(weight_offsets):
                    coeff = s.float32(s.load("w", s.integer("addi", weight_offset, tap)))
                    broadcast = s.compose([coeff] * X_TILE, "f32")
                    updated = s.add(previous[out], s.mul(activation, broadcast))
                    previous[out] = (s.value(f"arith.select {valid_lanes}, {updated}, {previous[out]} : {BOOLS}, {VECTOR}")
                                     if edge else updated)
        s.emit(f"scf.yield {previous[0]}, {previous[1]} : {VECTOR}, {VECTOR}")
        s.close()
        s.emit(f"scf.yield %sum#0, %sum#1 : {VECTOR}, {VECTOR}")

    channel_loop(False)
    s.next_branch()
    channel_loop(True)
    s.close()
    y_base = s.integer("muli", y, s.index(w))
    for channel, index in enumerate(couts):
        bias = s.float32(s.load("b", index))
        added = s.add(f"%outputs#{channel}", s.compose([bias] * X_TILE, "f32"))
        rounded = s.value(f"arith.truncf {added} : {VECTOR} to {HALVES}")
        channel_base = s.integer("addi", s.integer("muli", index, s.index(h * w)), y_base)
        for lane, out_x in enumerate(lane_x):
            elem = s.value(f"spirv.CompositeExtract {rounded}[{lane} : i32] : {HALVES}")
            target = s.integer("addi", channel_base, out_x)
            s.emit(f"memref.store {elem}, %out[{target}] : !out")
    s.close()
    aliases = [f"!{name} = memref<{row['elements']}x{row['type']}, #spirv.storage_class<StorageBuffer>>"
               for name, row in bindings.items()]
    args = ", ".join(f"%{name}: !{name}" for name in bindings)
    return "\n".join(aliases + [
        f"module attributes {{gpu.container_module, spirv.target_env = #spirv.target_env<{vce}, #spirv.resource_limits<>>}} {{",
        "  gpu.module @span_c64_gpu {",
        f"    gpu.func @conv({args}) kernel",
        "      attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [16,8,1]>} {",
        *s.lines, "      gpu.return", "    }", "  }", "}", "",
    ])


def compile_shader(out, mlir, vce, vector):
    out.mkdir(exist_ok=True)
    gpu = out / "conv-gpu.mlir"
    intermediate = out / "conv-container.mlir"
    dialect = out / "conv-spirv.mlir"
    binary = out / "conv.spv"
    gpu.write_text(mlir)
    commands = [
        [scalar.TOOLS / "mlir-opt", gpu, "--verify-each", "--canonicalize", "--cse", "--convert-gpu-to-spirv",
         "--spirv-lower-abi-attrs", "-o", intermediate],
        [scalar.TOOLS / "mlir-translate", "--no-implicit-module", "--serialize-spirv", dialect, "-o", binary],
        ["spirv-val", "--target-env", "vulkan1.3", binary],
    ]
    for label, command in zip(("lower", "serialize", "validate"), commands, strict=True):
        code = scalar.execute(command, out / f"{label}.log")
        scalar.need(code == 0, f"{label} exit {code}, voir {out}")
        if label == "lower":
            text = intermediate.read_text()
            fragment = text[text.index("  spirv.module"):text.index("  gpu.module")].strip()
            fragment = fragment.replace("Logical GLSL450 {", f"Logical GLSL450 requires {vce} {{", 1)
            for i in range(3):
                slot = f"@conv_arg_{i} bind(0, {i})"
                scalar.need(fragment.count(slot) == 1, f"Liaison {i}")
                fragment = fragment.replace(slot, f"{slot} {{non_writable}}", 1)
            fragment = re.sub(r"( = spirv\.F(?:Add|Mul) [^\n]+?)( : (?:f32|vector<4xf32>))$",
                              r"\1 {no_contraction}\2", fragment, flags=re.MULTILINE)
            dialect.write_text(fragment + "\n")

    assembly = subprocess.check_output(["spirv-dis", binary], text=True, timeout=15)
    (out / "conv.spvasm").write_text(assembly)
    bindings = sorted(map(int, re.findall(r"\bBinding (\d+)", assembly)))
    readonly = sorted(map(int, re.findall(r"OpDecorate %conv_arg_(\d+) NonWritable", assembly)))
    adds = re.findall(r"^\s*%(\w+) = OpFAdd %(\w+)", assembly, re.MULTILINE)
    mults = re.findall(r"^\s*%(\w+) = OpFMul %(\w+)", assembly, re.MULTILINE)
    precise = set(re.findall(r"OpDecorate %(\w+) NoContraction", assembly))
    scalar.need(bindings == [0, 1, 2, 3] and readonly == [0, 1, 2]
                and 'OpEntryPoint GLCompute %conv "conv"' in assembly and "LocalSize 16 8 1" in assembly
                and "StorageBuffer16BitAccess" in assembly and "OpFConvert" in assembly
                and mults and adds and all(name in precise for name, _ in [*adds, *mults])
                and all((dtype == "v4float") == vector for _, dtype in [*adds, *mults])
                and " Fma " not in assembly and "OpLoopMerge" in assembly, "ABI ou calcul SPIR-V")
    return {"gpu_mlir_sha256": scalar.sha(gpu), "spirv_mlir_sha256": scalar.sha(dialect),
            "spirv_sha256": scalar.sha(binary), "bindings": bindings, "read_only": readonly,
            "vector_fmul": len(mults) if vector else 0, "vector_fadd": len(adds) if vector else 0,
            "floating_ops_no_contraction": len(mults) + len(adds),
            "commands": [[str(arg) for arg in command] for command in commands]}


def prove():
    _, ci, h, w, co, *_ = SHAPE
    scalar.need(w % X_TILE == 0 and co % C_TILE == 0, "Dernière tuile complète")
    width_tiles = w // X_TILE
    grid = [(width_tiles + 15) // 16, (h + 7) // 8, co // C_TILE]
    xs = [4 * (gx * 16 + tx) + lane for gx in range(grid[0]) for tx in range(16)
          if (gx * 16 + tx) < width_tiles for lane in range(X_TILE)]
    ys = [gy * 8 + ty for gy in range(grid[1]) for ty in range(8) if gy * 8 + ty < h]
    cs = [C_TILE * g + i for g in range(grid[2]) for i in range(C_TILE)]
    scalar.need(xs == list(range(w)) and ys == list(range(h)) and cs == list(range(co)), "Bijection de sortie")
    terms = [(c, ky, kx) for c in range(ci) for ky in range(3) for kx in range(3)]
    scalar.need(all(c * 9 + ky * 3 + kx == ordinal for ordinal, (c, ky, kx) in enumerate(terms)),
                "Ordre de la réduction")
    for y in range(h):
        for x in range(0, w, X_TILE):
            interior = 0 < x and x + X_TILE < w and 0 < y < h - 1
            if interior:
                scalar.need(0 <= x - 1 and x + X_TILE < w and 0 <= y - 1 and y + 1 < h,
                            "Intervalle de la tuile intérieure")
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True)
    route = json.loads(RECEIPT.read_text())["routes"][EXACT]
    scalar.need(tuple(route["push_constants"]) == SHAPE, EXACT)
    witness, scalar_grid, vce, bindings = scalar.shader(route)
    scalar.need(all(row["type"] == "f16" for row in bindings.values()), "Tenseurs du témoin FP16")
    grid = prove()
    scalar_result = compile_shader(out / "ordered-scalar", witness, vce, vector=False)
    tiled_result = compile_shader(out / "tiled", generate(bindings, vce), vce, vector=True)
    result = {"scope": "compilateur et preuve d'indexation CPU, aucun GPU", "route": EXACT,
              "weight_sha256": route["weight"]["sha256"], "bias_sha256": route["bias"]["sha256"],
              "route_receipt_sha256": scalar.sha(RECEIPT), "bindings": bindings,
              "local_size": [16, 8, 1], "scalar_grid": scalar_grid, "tiled_grid": grid,
              "thread_tile_x_out_channels": [X_TILE, C_TILE], "reduction_order": ["ci", "ky", "kx"],
              "scalar_no_contraction": scalar_result, "tiled": tiled_result}
    (out / "receipt.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"SPAN C64 MLIR validé, groupes {grid}, tuile {X_TILE} pixels × {C_TILE} sorties")


if __name__ == "__main__":
    main()
