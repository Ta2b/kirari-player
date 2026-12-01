#!/usr/bin/env python3
"""Construit un module Vulkan RC11 privé avec la seule Conv stem Balanced injectée."""

import argparse
import ctypes
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from parity import JOBS, ROUTES, UP, load_weights, need, sha  # noqa: E402
from mlir_conv_corpus import TOOLS, lower, shader  # noqa: E402

UPGRADE = UP.parent
BUILD = UPGRADE / "build"
ORIGINAL = UPGRADE / "src/src"
RC11 = UPGRADE / "rc115-stack-only-candidate/src"
ARTIFACT = UPGRADE / "span-full-acc32-retune4x8-local-v1/candidate-full-acc32-tile4x8-local.ajpvk"
MOTION_RECEIPT = ROUTES.parents[2] / "rife-fused-diagnostic/wide-private/motion-b2-private/engine-private/build-v1.json"
CASE = "onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx:graph/41"
ENGINE = "gpu/vulkan/backend/net_engine.cpp"
ENGINE_SHA = "af9bf49a7c7c52f28fd8e6b9444c6af7f27aee394ad53e34bd8c09af7da924d6"


def substitute(text, before, after):
    need(text.count(before) == 1, f"une occurrence attendue : {before[:80]}")
    return text.replace(before, after)


def call(args, log, timeout=60):
    args = list(map(str, args))
    with log.open("w") as stream:
        stream.write(shlex.join(args) + "\n")
        stream.flush()
        subprocess.run(args, cwd=BUILD, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)


def prepare_shader(out, cfg, weights, bias):
    text, grid, vce, bindings = shader(cfg)
    need(grid == [60, 68, 64] and bindings["x"]["elements"] == 12 * 540 * 960 and
         bindings["out"]["elements"] == 64 * 540 * 960 and bias is not None, "route stem ou paramètres inattendus")
    for key, step in (("x", 16), ("out", 256)):
        original = bindings[key]["elements"]
        length = step * 540 * 960
        need(text.count(f"memref<{original}xf16,") == 2, "interfaces stem inattendues")
        text = text.replace(f"memref<{original}xf16,", f"memref<{length}xf16,")
        bindings[key]["elements"] = length
    text = substitute(text, "      %cin = arith.constant 12 : index\n",
                      "      %x_stride = arith.constant 16 : index\n      %y_stride = arith.constant 256 : index\n")
    start = text.index("            %nci =")
    end = text.index("            %w_major =", start)
    text = text[:start] + """            %nh = arith.muli %batch, %height : index
            %nhy = arith.addi %nh, %p_y : index
            %nhyw = arith.muli %nhy, %width : index
            %pixel = arith.addi %nhyw, %p_x : index
            %x_base = arith.muli %pixel, %x_stride : index
            %src_index = arith.addi %x_base, %c : index
""" + text[end:]
    old_out = """        %out_base = arith.muli %z, %out_h : index
        %out_row = arith.addi %out_base, %y : index
        %out_row_w = arith.muli %out_row, %out_w : index
        %out_index = arith.addi %out_row_w, %x_coord : index
"""
    new_out = """        %out_base = arith.muli %batch, %out_h : index
        %out_row = arith.addi %out_base, %y : index
        %out_row_w = arith.muli %out_row, %out_w : index
        %out_pixel = arith.addi %out_row_w, %x_coord : index
        %out_channels = arith.muli %out_pixel, %y_stride : index
        %out_index = arith.addi %out_channels, %co : index
"""
    text = substitute(text, old_out, new_out)
    text = substitute(text, "        %rounded = arith.truncf %biased : f32 to f16\n", """        %lower = arith.constant -65504.0 : f32
        %upper = arith.constant 65504.0 : f32
        %underflow = arith.cmpf olt, %biased, %lower : f32
        %lowered = arith.select %underflow, %lower, %biased : f32
        %overflow = arith.cmpf ogt, %lowered, %upper : f32
        %clamped = arith.select %overflow, %upper, %lowered : f32
        %rounded = arith.truncf %clamped : f32 to f16
""")
    generated = lower(text, out, vce, bindings)
    need(generated["abi_verified"], "le SPIR-V MLIR n'a pas passé son audit")
    dialect = (out / "conv-spirv.mlir").read_text()
    runtime_entry, renamed = re.subn(r"@conv\b", "@main", dialect)
    need(renamed == 3, "point d'entrée et mode d'exécution MLIR inattendus")
    mlir_file = out / "stem-main.mlir"
    mlir_file.write_text(runtime_entry)
    runtime_spirv = out / "stem-main.spv"
    call([TOOLS / "mlir-translate", "--no-implicit-module", "--serialize-spirv", mlir_file, "-o", runtime_spirv],
         out / "serialize-main.log")
    call(["spirv-val", "--target-env", "vulkan1.3", runtime_spirv], out / "validate-main.log")
    asm = subprocess.check_output(["spirv-dis", runtime_spirv], text=True)
    need('OpEntryPoint GLCompute %main "main"' in asm and "LocalSize 16 8 1" in asm, "ABI main invalide")
    (out / "stem-main.spvasm").write_text(asm)

    def array(name, values, ctype, width):
        flat = np.asarray(values).ravel()
        lines = (", ".join(f"0x{int(x):0{width}x}u" for x in flat[i:i + 8]) for i in range(0, len(flat), 8))
        return f"inline constexpr std::array<{ctype}, {len(flat)}> {name}{{\n" + ",\n".join(lines) + "\n};\n"

    words = ("namespace kirari::gpu::vk::net::private_mlir {\n"
             "inline constexpr std::array<std::uint32_t, 3> kStemGroups{60, 68, 64};\n"
             + array("kStemWords", np.fromfile(runtime_spirv, dtype="<u4"), "std::uint32_t", 8)
             + array("kStemWeights", weights.view("<u2"), "std::uint16_t", 4)
             + array("kStemBias", bias.view("<u2"), "std::uint16_t", 4) + "}\n")
    (out / "mlir_span_stem_words.inc").write_text(words)
    return {"shader": str(runtime_spirv), "shader_sha256": sha(runtime_spirv), "grid": grid, "bindings": bindings,
            "layout": "x Nhwc16 stride16; y alias C64 dans C256 Nhwc16 stride256, décalage 0", "spirv_val": True}


def definitions(output, *, source=None, obj=None):
    result = []
    skip = False
    for token in output:
        if skip:
            skip = False
            continue
        if token == "-o":
            skip = True
            continue
        if token.startswith("-Wl,--dependency-file="):
            continue
        if source and token == source:
            result.append(str(obj))
        else:
            result.append(token.replace(str(ORIGINAL), str(RC11)))
    return result


def ninja_link(target):
    line = subprocess.check_output(["ninja", "-C", BUILD, "-t", "commands", target], text=True).splitlines()[-1]
    command = shlex.split(line)
    need(command[:2] == [":", "&&"] and command[-2:] == ["&&", ":"], "commande de lien inattendue")
    return command[2:-2]


def compile_obj(database, tu, src, dest, log):
    row, = [r for r in database if Path(r["file"]).name == tu]
    args = definitions(shlex.split(row["command"]), source=row["file"], obj=src)
    call([*args, "-I" + str(HERE), "-I" + str(dest.parent), "-Werror", "-o", dest], log, 120)


def read_abi(module):
    library = ctypes.CDLL(str(module))
    library.kirari_backend_abi.restype = ctypes.c_uint32
    library.kirari_backend_layout.restype = ctypes.c_uint64
    return [library.kirari_backend_abi(), f"{library.kirari_backend_layout():016x}"]


def prepare_player(out, archive, motion):
    engine = RC11 / ENGINE
    need(sha(engine) == sha(ORIGINAL / ENGINE) == ENGINE_SHA, "TU NetEngine divergente")
    source = engine.read_text()
    pivot = '#include "gpu/vulkan/backend/net_engine.h"\n'
    source = substitute(source, pivot, pivot + '\n#include <iostream>\n\n#include "stem_inject.h"\n')
    guard = '  if (program.dispatches.empty()) return mismatch("programme sans dispatch");\n'
    source = substitute(source, guard, guard + """  const auto inject = private_mlir::inject(graph, program);
  if (!inject) return mismatch(inject.error());
  if (*inject) std::clog << "SPAN MLIR privé actif : stem Balanced Nhwc16 16->256\\n";
""")
    source = substitute(source, "    const std::span<const std::uint32_t> words = spirv::words(d.shader);\n",
                        "    const std::span<const std::uint32_t> words = d.shader == private_mlir::kShader\n"
                        "        ? std::span<const std::uint32_t>(private_mlir::kStemWords) : spirv::words(d.shader);\n")
    overlay = out / "net_engine.cpp"
    overlay.write_text(source)
    database = json.loads((BUILD / "compile_commands.json").read_text())
    pre_obj = out / "preflight.o"
    compile_obj(database, "onnx_info_main.cpp", HERE / "preflight.cpp", pre_obj, out / "preflight.compile.log")
    pre_binary = out / "preflight"
    plan_link = [str(pre_obj) if p.endswith("onnx_info_main.cpp.o") else p
                 for p in definitions(ninja_link("kirari_onnx_info"))]
    call([*plan_link, "-o", pre_binary], out / "preflight.link.log")
    call([pre_binary, ARTIFACT], out / "preflight.run.log")

    obj = out / "net_engine.o"
    compile_obj(database, "net_engine.cpp", overlay, obj, out / "module.compile.log")
    base = BUILD / "src/gpu/vulkan/backend/kirari_backend_vulkan.so"
    motion_shaders = {}
    if motion:
        prior = json.loads(MOTION_RECEIPT.read_text())
        base = Path(prior["module"]["file"])
        need(sha(base) == prior["module"]["sha256"], "module motion témoin différent")
        args = definitions(prior["commands"]["link"])
        entry = next(Path(arg) for arg in args if arg.endswith("/compile/entry.cpp.o"))
        need(sha(entry) == prior["objects"]["entry.cpp"]["sha256"], "entrée du plugin motion différente")
        for name, digest in prior["shaders"].items():
            shader_path = entry.parent / (name + ".spv")
            need(sha(shader_path) == digest, f"shader motion différent : {name}")
            motion_shaders[name] = shader_path
    else:
        args = definitions(ninja_link("kirari_backend_vulkan"))
    original, = [a for a in args if a.endswith("libkirari_vk_backend.a")]
    if motion:
        need(sha(Path(original)) == prior["archive"]["private_sha256"], "archive motion différente")
    offset = args.index(original)
    if archive:
        args[offset] = str(archive)
    link_map = out / "module.map"
    args[offset:offset] = [str(obj), "-Wl,-Map," + str(link_map)]
    module = out / "kirari_backend_vulkan.so"
    call([*args, "-o", module], out / "module.link.log", 120)
    need("libkirari_vk_backend.a(net_engine.cpp.o)" not in link_map.read_text(), "membre NetEngine stock extrait par erreur")
    map_sha = sha(link_map)
    link_map.unlink()
    need(read_abi(base) == read_abi(module), "interface backend modifiée")
    module_bytes = module.read_bytes()
    need((out / "stem-main.spv").read_bytes() in module_bytes, "shader absent du module privé")
    need(all(path.read_bytes() in module_bytes for path in motion_shaders.values()), "code RIFE motion absent")
    return {"plugin": str(module), "plugin_sha256": sha(module), "abi": read_abi(module), "link_map_sha256": map_sha,
            "source_sha256": sha(overlay), "preflight": (out / "preflight.run.log").read_text().splitlines()[-1],
            "stock_artefact": str(ARTIFACT), "stock_artefact_sha256": sha(ARTIFACT),
            "parent_archive": str(archive or BUILD / original), "parent_archive_sha256": sha(archive or BUILD / original),
            "control_module": str(base), "control_module_sha256": sha(base),
            "rife_motion_shaders_unchanged": {name: sha(path) for name, path in motion_shaders.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=UP / "mlir-parity/player/injection-v1")
    parent = parser.add_mutually_exclusive_group()
    parent.add_argument("--backend-archive", type=Path)
    parent.add_argument("--motion", action="store_true", help="partir du vrai module lecteur RIFE B2 motion")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    routes = json.loads(ROUTES.read_text())["routes"]
    jobs = json.loads(JOBS.read_text())["pieces"]
    w, b = load_weights(jobs[CASE], routes[CASE])
    proof = {"case": CASE, "operator": jobs[CASE]["node"], "job_sha256": jobs[CASE]["sha256"],
             "weight_sha256": routes[CASE]["weight"]["sha256"], "bias_sha256": routes[CASE]["bias"]["sha256"],
             "gpu_accessed": False}
    proof |= prepare_shader(output, routes[CASE], w, b)
    proof |= prepare_player(output, args.backend_archive.resolve() if args.backend_archive else None, args.motion)
    (output / "receipt.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps({"private_module": proof["plugin"], "abi": proof["abi"], "preflight": proof["preflight"]}))
