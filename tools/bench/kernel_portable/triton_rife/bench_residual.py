"""Prépare en AOT et compare les huit ResConv C32 du dernier bloc RIFE 4.25."""
import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from bench import essai_exclusif, samples
from bench_d1 import quality
from finish import FINISH_OPTIONS
from residual import residual_c32, residual_c32_halo


def layers(path, block=4, channels=32):
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(path)
    names = {node.name: node for node in model.graph.node}
    values = {tensor.name: tensor for tensor in model.graph.initializer}
    result = []
    for layer in range(8):
        key = f"block{block}.convblock.{layer}"
        prefix = f"/block{block}/convblock/convblock.{layer}"
        conv = names[f"{prefix}/conv/Conv"]
        beta_node = names[f"{prefix}/Mul"]
        add = names[f"{prefix}/Add"]
        alpha = names[f"{prefix}/relu/LeakyRelu"]
        attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
        expected = {"strides": [1, 1], "dilations": [1, 1], "group": 1,
                    "kernel_shape": [3, 3], "pads": [1, 1, 1, 1]}
        if (conv.op_type != "Conv" or attrs != expected
                or list(conv.input[1:]) != [key + ".conv.weight", key + ".conv.bias"]
                or beta_node.op_type != "Mul" or set(beta_node.input) != {conv.output[0], key + ".beta"}
                or add.op_type != "Add" or set(add.input) != {conv.input[0], beta_node.output[0]}
                or alpha.op_type != "LeakyRelu" or list(alpha.input) != [add.output[0]]
                or [attribute.name for attribute in alpha.attribute] != ["alpha"]):
            raise ValueError(f"{key} : bloc résiduel 3×3 inattendu")
        w, b, beta = (numpy_helper.to_array(values[key + suffix]).astype(np.float32)
                      for suffix in (".conv.weight", ".conv.bias", ".beta"))
        if w.shape != (channels, channels, 3, 3) or b.shape != (channels,) or beta.size != channels:
            raise ValueError(f"{key} : convolutions C{channels} attendues")
        scales = beta.reshape(channels)
        folded = (w * scales[:, None, None, None]).astype("<f2")
        folded_bias = (b * scales).astype("<f4")
        slope = np.full(channels, helper.get_attribute_value(alpha.attribute[0]), dtype="<f4")
        result.append((folded, folded_bias, slope))
    return result


def config(variant, height, width, tile, amd):
    if variant == "halo":
        return residual_c32_halo, {"H": height, "W": width, "ROWS": 2, "COLUMNS": 32, "AMD": amd}, (
            triton.cdiv(width, 32), triton.cdiv(height, 2), 1)
    return residual_c32, {"H": height, "W": width, "TILE": tile}, (
        triton.cdiv(height * width, tile), 1, 1)


def compile_target(dest, architecture, height, width, tile, source_model, variant):
    amd = architecture == "gfx1152"
    target = GPUTarget("hip", "gfx1152", 32) if amd else GPUTarget("cuda", 89, 32)
    code, constants, grid = config(variant, height, width, tile, amd)
    signature = {name: "constexpr" if name in constants else "*fp32" if name in ("Bias", "Slope") else "*fp16"
                 for name in code.arg_names}
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(5)}
    ast = (GluonASTSource if variant == "halo" else ASTSource)(code, signature, constexprs=constants, attrs=attrs)
    program = triton.compile(ast, target=target, options=dict(num_warps=4, **FINISH_OPTIONS))
    meta = program.metadata
    if meta.global_scratch_size or meta.profile_scratch_size:
        raise RuntimeError("Le noyau exige un scratch implicite")
    dest.mkdir(parents=True, exist_ok=True)
    names = ("hsaco", "amdgcn") if amd else ("cubin", "ptx")
    for ext in names:
        data = program.asm[ext]
        (dest / f"resconv.{ext}").write_bytes(data if isinstance(data, bytes) else data.encode())
    body = layers(source_model)
    np.stack([w.transpose(2, 3, 1, 0) for w, _, _ in body]).tofile(dest / "poids.f16")
    np.stack([b for _, b, _ in body]).tofile(dest / "biais.f32")
    np.stack([s for _, _, s in body]).tofile(dest / "pente.f32")
    with source_model.open("rb") as file:
        model_hash = hashlib.file_digest(file, "sha256").hexdigest()
    spec = {"abi": 1, "modele_sha256": model_hash, "gpu": architecture,
            "forme_hwc": [height, width, 32], "symbole": program.name,
            "binaire": f"resconv.{names[0]}", "variante": variant, "grille": grid,
            "threads": meta.warp_size * meta.num_warps, "partage": meta.shared,
            "arguments": ["entree", "poids", "biais", "pente", "sortie", "0", "0"],
            "poids_par_couche_f16": [9, 32, 32], "biais_et_pente_par_couche_f32": [32]}
    (dest / "plan.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(spec, flush=True)


def native_api(path):
    dll = ctypes.CDLL(str(path.resolve()))
    pack = dll.rife_residual_pack
    pack.argtypes, pack.restype = [ctypes.c_void_p] * 2, None
    launch = dll.rife_residual_native
    launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    launch.restype = ctypes.c_int
    uses_halo = dll.rife_residual_uses_halo
    uses_halo.argtypes, uses_halo.restype = [], ctypes.c_bool
    return pack, launch, uses_halo()


def upload(torch, model, pack):
    package = []
    for w, b, s in layers(model):
        cuda_dense = np.ascontiguousarray(w.transpose(0, 2, 3, 1))
        native = np.empty_like(cuda_dense)
        pack(cuda_dense.ctypes.data, native.ctypes.data)
        tl_weights = np.ascontiguousarray(w.transpose(2, 3, 1, 0))
        package.append(tuple(torch.from_numpy(x).cuda() for x in (native, tl_weights, b, s)))
    return package


def compare(torch, source, params, native, native_halo, tile, timed, variant, label):
    h, w, _ = source.shape
    variants = ("direct",) if variant == "direct" else ("direct", variant)
    modes = ("cuda", *variants)
    buffers = {mode: [torch.empty_like(source), torch.empty_like(source)] for mode in modes}
    current = dict.fromkeys(modes, source)
    compiled = {}
    checks = {mode: [] for mode in variants}

    def enqueue(mode, weight, x, y):
        c_w, t_w, b, s = weight
        if mode == "cuda":
            ptrs = [v.data_ptr() for v in (x, c_w, b, s, y)]
            err = native(*ptrs, h, w, torch.cuda.current_stream().cuda_stream)
            if err:
                raise RuntimeError(f"ResConv CUDA : erreur {err}")
            return
        function, const, grid = config(mode, h, w, tile, False)
        return function[grid](x, t_w, b, s, y, **const, num_warps=4, **FINISH_OPTIONS)

    for i, p in enumerate(params):
        j = i % 2
        for mode in modes:
            target = buffers[mode][j]
            value = enqueue(mode, p, current[mode], target)
            if value:
                compiled.setdefault(mode, (value.n_regs, value.n_spills))
            current[mode] = target
        for mode in variants:
            diff = quality(torch, current[mode], current["cuda"])
            if not math.isfinite(diff["max"]) or diff["max"] > 0.008 or diff["rms"] > 0.0005:
                raise RuntimeError(f"{label}, {mode}, couche {i}: {diff}")
            checks[mode].append(diff)

    def body(mode):
        x = source
        for i, p in enumerate(params):
            y = buffers[mode][i % 2]
            enqueue(mode, p, x, y)
            x = y

    result = {"forme": [h, w], "source": label, "reference_cuda_halo": native_halo,
              "compilation_registres_spills": compiled, "precision": checks}
    if timed:
        timed_results = {}
        for mode in variants:
            pair = {"cuda": [], mode: []}
            for name in ("cuda", mode, mode, "cuda"):
                pair[name].append(samples(torch, lambda: body(name), timed))
            timed_results[mode] = pair
        result["rejeu_abba_ms"] = timed_results
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    job = parser.add_mutually_exclusive_group(required=True)
    job.add_argument("--compile", type=Path, help="Dossier du paquet AOT")
    job.add_argument("--native", type=Path, help="Bibliothèque CUDA pour la comparaison")
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, help="Dossier shape.txt et input.f16 HWC32")
    parser.add_argument("--arch", choices=("sm89", "gfx1152"), default="sm89")
    parser.add_argument("--height", type=int, default=272)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--tile", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--halo", action="store_true", help="Inclut la variante à halo partagé Gluon")
    parser.add_argument("--passes", type=int, default=80)
    args = parser.parse_args()
    if min(args.height, args.width) <= 0 or args.passes < 0 or (args.native and not args.fixture):
        parser.error("Dimensions positives, passes positives ou nulles et fixture requise pour --native")
    variant = "halo" if args.halo else "direct"
    if args.compile:
        compile_target(args.compile, args.arch, args.height, args.width, args.tile, args.onnx, variant)
    else:
        import torch

        with essai_exclusif():
            pack, launch, native_halo = native_api(args.native)
            params = upload(torch, args.onnx, pack)
            h, w = map(int, (args.fixture / "shape.txt").read_text().split()[:2])
            source = np.fromfile(args.fixture / "input.f16", dtype="<f2").reshape(h, w, 32)
            compare(torch, torch.from_numpy(np.ascontiguousarray(source[:19, :47])).cuda(),
                    params, launch, native_halo, args.tile, 0, variant, "crop")
            compare(torch, torch.from_numpy(source).cuda(), params, launch, native_halo,
                    args.tile, args.passes, variant, str(args.fixture))
