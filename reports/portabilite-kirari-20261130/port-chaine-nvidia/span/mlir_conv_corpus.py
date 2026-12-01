#!/usr/bin/env python3
"""Abaisse les convolutions ONNX fixes en modules MLIR GPU puis SPIR-V Vulkan."""

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
TOOLS = ROOT / "build/chantier-nvidia/portable-toolchains-v1/llvm23/bin"
LOCAL = [16, 8, 1]
TYPES = {"FLOAT": "f32", "FLOAT16": "f16"}


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def invocations(route):
    dims = route["push_constants"]
    n, ci, h, w, co, oh, ow, kh, kw, sy, sx, dy, dx, py, px, groups, transposed, bias, half = dims
    need(len(dims) == 19 and min(n, ci, h, w, co, oh, ow, kh, kw, sy, sx, dy, dx, groups) > 0
         and min(py, px) >= 0 and ci % groups == co % groups == 0, "dimensions et groupes")
    need(route["shape"] == [n, ci, h, w] and route["output_shape"] == [n, co, oh, ow]
         and route["layout"] == "NCHW" and route["op"] in ("Conv", "ConvTranspose")
         and bool(transposed) == (route["op"] == "ConvTranspose"), "ABI convolution")
    need(route["weights_layout"] == ("IOHW" if transposed else "OIHW"), "layout des poids")
    need(route["weight"]["shape"] == ([ci, co // groups, kh, kw] if transposed else [co, ci // groups, kh, kw]),
         "forme des poids")
    need(bool(bias) == bool(route["bias"]) and bool(half) == route["output_round_half"], "drapeaux biais et précision")
    wt = TYPES[route["weight"]["dtype"]]
    bt = TYPES[route["bias"]["dtype"]] if bias else None
    out = "f16" if half else "f32"
    need(bias == 0 or route["bias"]["shape"] == [co], "forme du biais")
    grid = [(ow + LOCAL[0] - 1) // LOCAL[0], (oh + LOCAL[1] - 1) // LOCAL[1], n * co]
    need(max(grid) <= 65535, "grille hors Vulkan")
    return tuple(dims), wt, bt, out, grid


def shader(route):
    dims, wt, bt, out, grid = invocations(route)
    n, ci, h, w, co, oh, ow, kh, kw, sy, sx, dy, dx, py, px, groups, transposed, bias, half = dims
    cg, og = ci // groups, co // groups
    tap = kh * kw
    types = {"x": (n * ci * h * w, wt), "w": (co * cg * tap, wt)}
    if bias:
        types["b"] = (co, bt)
    types["out"] = (n * co * oh * ow, out)
    mem = {k: f"memref<{length}x{dtype}, #spirv.storage_class<StorageBuffer>>" for k, (length, dtype) in types.items()}
    args = ", ".join(f"%{k}: {value}" for k, value in mem.items())
    needs_half = any(t == "f16" for _, t in types.values())
    vce = "#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>" if needs_half else "#spirv.vce<v1.3, [Shader], []>"
    constants = {"zero": 0, "one": 1, "wgroup_x": LOCAL[0], "wgroup_y": LOCAL[1], "width": w, "height": h,
                 "cout": co, "cin": ci, "out_w": ow, "out_h": oh, "kw": kw, "tap": tap, "k_end": cg * tap,
                 "stride_y": sy, "stride_x": sx, "dilation_y": dy, "dilation_x": dx, "pad_y": py, "pad_x": px,
                 "cin_group": cg, "cout_group": og}
    constant_ir = "\n".join(f"      %{k} = arith.constant {v} : index" for k, v in constants.items())

    def axis(axis_name, tap_name):
        axis_type = "height" if axis_name == "y" else "width"
        output_coord = "%y" if axis_name == "y" else "%x_coord"
        initial = f"""          %d_{axis_name} = arith.muli %{tap_name}, %dilation_{axis_name} : index
"""
        if transposed:
            initial += f"""          %out_pad_{axis_name} = arith.addi {output_coord}, %pad_{axis_name} : index
          %num_{axis_name} = arith.subi %out_pad_{axis_name}, %d_{axis_name} : index
          %p_{axis_name} = arith.divui %num_{axis_name}, %stride_{axis_name} : index
          %rem_{axis_name} = arith.remui %num_{axis_name}, %stride_{axis_name} : index
          %rem_ok_{axis_name} = arith.cmpi eq, %rem_{axis_name}, %zero : index
          %p_ok_{axis_name} = arith.cmpi ult, %p_{axis_name}, %{axis_type} : index
          %ok_{axis_name} = arith.andi %rem_ok_{axis_name}, %p_ok_{axis_name} : i1
"""
        else:
            initial += f"""          %strided_{axis_name} = arith.muli {output_coord}, %stride_{axis_name} : index
          %plus_{axis_name} = arith.addi %strided_{axis_name}, %d_{axis_name} : index
          %p_{axis_name} = arith.subi %plus_{axis_name}, %pad_{axis_name} : index
          %ok_{axis_name} = arith.cmpi ult, %p_{axis_name}, %{axis_type} : index
"""
        return initial

    major_axes = "%c, %cout_group" if transposed else "%co, %cin_group"
    inner_channel = "%co_local" if transposed else "%ci_local"
    operands_ir = ""
    xv, wv = "%activation", "%weight"
    if wt == "f16":
        operands_ir = """          %activation_f32 = arith.extf %activation : f16 to f32
          %weight_f32 = arith.extf %weight : f16 to f32
"""
        xv, wv = "%activation_f32", "%weight_f32"
    epilogue_ir = ""
    yv = "%final"
    if bias:
        epilogue_ir += f"        %bval = memref.load %b[%co] : {mem['b']}\n"
        bv = "%bval"
        if bt == "f16":
            epilogue_ir += "        %bias_f32 = arith.extf %bval : f16 to f32\n"
            bv = "%bias_f32"
        epilogue_ir += f"        %biased = arith.addf %final, {bv} : f32\n"
        yv = "%biased"
    if half:
        epilogue_ir += f"        %rounded = arith.truncf {yv} : f32 to f16\n"
        yv = "%rounded"
    mlir = f"""module attributes {{gpu.container_module, spirv.target_env = #spirv.target_env<{vce}, #spirv.resource_limits<>>}} {{
  gpu.module @conv_kernel {{
    gpu.func @conv({args}) kernel
      attributes {{spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [{LOCAL[0]},{LOCAL[1]},{LOCAL[2]}]>}} {{
{constant_ir}
      %fzero = arith.constant 0.0 : f32
      %bx = gpu.block_id x
      %by = gpu.block_id y
      %z = gpu.block_id z
      %tx = gpu.thread_id x
      %ty = gpu.thread_id y
      %base_x = arith.muli %bx, %wgroup_x : index
      %base_y = arith.muli %by, %wgroup_y : index
      %x_coord = arith.addi %base_x, %tx : index
      %y = arith.addi %base_y, %ty : index
      %co = arith.remui %z, %cout : index
      %batch = arith.divui %z, %cout : index
      %group = arith.divui %co, %cout_group : index
      %co_local = arith.remui %co, %cout_group : index
      %ci_base = arith.muli %group, %cin_group : index
      %in_x = arith.cmpi ult, %x_coord, %out_w : index
      %in_y = arith.cmpi ult, %y, %out_h : index
      %in_bounds = arith.andi %in_x, %in_y : i1
      scf.if %in_bounds {{
        %final = scf.for %k = %zero to %k_end step %one iter_args(%sum = %fzero) -> f32 {{
          %ci_local = arith.divui %k, %tap : index
          %c = arith.addi %ci_base, %ci_local : index
          %t = arith.remui %k, %tap : index
          %ky = arith.divui %t, %kw : index
          %kx = arith.remui %t, %kw : index
{axis("y", "ky")}{axis("x", "kx")}          %inside = arith.andi %ok_y, %ok_x : i1
          %next = scf.if %inside -> f32 {{
            %nci = arith.muli %batch, %cin : index
            %nc = arith.addi %nci, %c : index
            %nch = arith.muli %nc, %height : index
            %ncy = arith.addi %nch, %p_y : index
            %ncyw = arith.muli %ncy, %width : index
            %src_index = arith.addi %ncyw, %p_x : index
            %w_major = arith.muli {major_axes} : index
            %w_channel = arith.addi %w_major, {inner_channel} : index
            %w_base = arith.muli %w_channel, %tap : index
            %w_index = arith.addi %w_base, %t : index
            %activation = memref.load %x[%src_index] : {mem['x']}
            %weight = memref.load %w[%w_index] : {mem['w']}
{operands_ir}            %product = arith.mulf {xv}, {wv} : f32
            %partial = arith.addf %sum, %product : f32
            scf.yield %partial : f32
          }} else {{
            scf.yield %sum : f32
          }}
          scf.yield %next : f32
        }}
{epilogue_ir}        %out_base = arith.muli %z, %out_h : index
        %out_row = arith.addi %out_base, %y : index
        %out_row_w = arith.muli %out_row, %out_w : index
        %out_index = arith.addi %out_row_w, %x_coord : index
        memref.store {yv}, %out[%out_index] : {mem['out']}
      }}
      gpu.return
    }}
  }}
}}
"""
    return mlir, grid, vce, {k: {"binding": idx, "elements": length, "type": dtype}
                             for idx, (k, (length, dtype)) in enumerate(types.items())}


def execute(command, log):
    result = subprocess.run(command, capture_output=True, timeout=30, check=False)
    log.write_bytes(result.stdout + result.stderr)
    return result.returncode


def lower(src, case, vce, bindings):
    gpu = case / "conv-gpu.mlir"
    intermediate = case / "conv-container.mlir"
    dialect = case / "conv-spirv.mlir"
    spirv = case / "conv.spv"
    gpu.write_text(src)
    stages = [[TOOLS / "mlir-opt", gpu, "--verify-each", "--canonicalize", "--convert-gpu-to-spirv",
               "--spirv-lower-abi-attrs", "-o", intermediate],
              [TOOLS / "mlir-translate", "--no-implicit-module", "--serialize-spirv", dialect, "-o", spirv],
              ["spirv-val", "--target-env", "vulkan1.3", spirv]]
    result = {"mlir_gpu_sha256": sha(gpu)}
    for label, command in zip(("lower", "serialize", "validate"), stages, strict=True):
        result[label + "_exit"] = execute(command, case / (label + ".log"))
        if result[label + "_exit"]:
            return result
        if label == "lower":
            text = intermediate.read_text()
            start, end = text.index("  spirv.module"), text.index("  gpu.module")
            root = text[start:end].strip()
            token = "Logical GLSL450 {"
            need(root.count(token) == 1, "module SPIR-V inattendu")
            dialect.write_text(root.replace(token, f"Logical GLSL450 requires {vce} {{", 1) + "\n")
            result["mlir_spirv_sha256"] = sha(dialect)
    result["spirv_sha256"] = sha(spirv)
    assembly = subprocess.check_output(["spirv-dis", spirv], text=True, timeout=10)
    slots = sorted(int(slot) for slot in re.findall(r"\bBinding (\d+)", assembly))
    need(slots == list(range(len(bindings))) and 'OpEntryPoint GLCompute %conv "conv"' in assembly
         and "OpExecutionMode %conv LocalSize 16 8 1" in assembly and "OpLoopMerge" in assembly
         and "OpFMul" in assembly and "OpFAdd" in assembly, "ABI ou convolution SPIR-V inattendue")
    has_half = any(resource["type"] == "f16" for resource in bindings.values())
    need(has_half == ("OpCapability StorageBuffer16BitAccess" in assembly) == ("OpFConvert" in assembly),
         "précision SPIR-V inattendue")
    result["abi_verified"] = True
    return result


def run(receipt, jobs, out, limit):
    route_doc = json.loads(receipt.read_text())
    fixed_jobs = json.loads(jobs.read_text())
    need(fixed_jobs["inventory_sha256"] == route_doc["source_inventory_sha256"]
         and fixed_jobs["shapes_sha256"] == route_doc["shape_profiles_sha256"] and not fixed_jobs["unresolved"],
         "inventaire ou profils des ONNX fixes différents")
    extracted = fixed_jobs["pieces"]
    routes = route_doc["routes"]
    need(extracted.keys() == routes.keys(), "couverture des deux reçus différente")
    out.mkdir(parents=True, exist_ok=True)
    out_routes, modules = {}, {}
    for name, config in routes.items():
        source = extracted[name]
        need(sha(Path(source["path"])) == source["sha256"] and source["profile"]["input"] == config["shape"]
             and source["profile"]["output"] == config["output_shape"], name)
        text, grid, vce, bindings = shader(config)
        key = hashlib.sha256(text.encode()).hexdigest()
        if key not in modules and limit and len(modules) == limit:
            continue
        if key not in modules:
            case = out / key[:16]
            case.mkdir(exist_ok=True)
            modules[key] = lower(text, case, vce, bindings) | {"folder": case.name, "operators": config["op"],
                                                     "local": LOCAL, "grid": grid, "bindings": bindings}
        out_routes[name] = {"module": key, "onnx": source["sha256"], "weights": config["weight"]["sha256"],
                            "bias": config["bias"]["sha256"] if config["bias"] else None,
                            "op": config["op"], "uses_module": "spirv_sha256" in modules[key]}
    counts = Counter((route["op"], route["uses_module"]) for route in out_routes.values())
    summary = {f"{operator}_{'pass' if success else 'failed'}": n for (operator, success), n in counts.items()}
    report = {"scope": "Convolution scalaire isolée NCHW, sommes FP32, compilation seule", "source": sha(receipt),
              "jobs": sha(jobs), "counts": summary, "modules": modules, "routes": out_routes}
    (out / "mlir-corpus.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"modules": len(modules), "routes": len(out_routes), **summary}))
    return 0 if all(value == 0 for key, value in summary.items() if key.endswith("_failed")) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    raise SystemExit(run(args.receipt, args.jobs, args.out, args.limit))
