"""Compile l’encodeur RIFE 4.25 en AOT et le compare à CUDA FP32."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path

import numpy as np
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from bench import essai_exclusif, samples
from bench_d1 import quality
from bench_tail import Package, check
from encoder import encode_layer, encode_rgb_k32
from finish import FINISH_OPTIONS


def encoder_weights(path):
    import onnx
    from onnx import helper, numpy_helper

    graph = onnx.load(path).graph
    nodes = {n.name: n for n in graph.node}
    tensors = {v.name: v for v in graph.initializer}
    result = {}
    previous = None
    for i, shape in enumerate(((16, 3, 3, 3), (16, 16, 3, 3), (16, 16, 3, 3), (16, 4, 4, 4))):
        op = "Conv" if i < 3 else "ConvTranspose"
        conv = nodes[f"/encode/cnn{i}/{op}"]
        prefix = f"encode.cnn{i}."
        attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
        if (conv.op_type != op or (previous is not None and conv.input[0] != previous)
                or list(conv.input[1:]) != [prefix + "weight", prefix + "bias"]
                or attrs != {"dilations": [1, 1], "group": 1, "kernel_shape": list(shape[-2:]),
                             "pads": [1, 1, 1, 1], "strides": [2, 2] if i in (0, 3) else [1, 1]}):
            raise ValueError(f"{prefix} convolution incompatible")
        weights = numpy_helper.to_array(tensors[prefix + "weight"])
        bias = numpy_helper.to_array(tensors[prefix + "bias"])
        if (weights.shape != shape or bias.shape != ((4,) if i == 3 else (16,))
                or weights.dtype != np.float16 or bias.dtype != np.float16):
            raise ValueError(f"{prefix} formes FP16 attendues")
        if i < 3:
            relu_name = "relu" if i == 0 else f"relu_{i}"
            relu = nodes[f"/encode/{relu_name}/LeakyRelu"]
            values = {a.name: helper.get_attribute_value(a) for a in relu.attribute}
            if (relu.op_type != "LeakyRelu" or relu.input[0] != conv.output[0]
                    or values != {"alpha": 0.20000000298023224}):
                raise ValueError(f"{relu_name} activation incompatible")
            previous = relu.output[0]
        if i == 0:
            weights = np.pad(weights, ((0, 0), (0, 13), (0, 0), (0, 0)))
        if i < 3:
            matrix = weights.transpose(2, 3, 1, 0).reshape(9, 16, 16)
        else:
            matrix = np.zeros((9, 16, 16), dtype="<f2")
            for phase in range(4):
                py, px = divmod(phase, 2)
                for tap in range(9):
                    dy, dx = divmod(tap, 3)
                    yy, xx = dy - py, dx - px
                    if 0 <= yy < 2 and 0 <= xx < 2:
                        y, x = 3 - py - 2 * yy, 3 - px - 2 * xx
                        matrix[tap, :, 4 * phase:4 * (phase + 1)] = weights[:, :, y, x]
            bias = np.tile(bias, 4)
        result[f"w{i}"] = matrix
        result[f"b{i}"] = bias.astype("<f4")
    return result


def compile_encoder(base, model, architecture, height, width, tile, *, rgb_k32=False):
    h, w = height // 2, width // 2
    amd = architecture == "gfx1152"
    target = GPUTarget("hip", "gfx1152", 32) if amd else GPUTarget("cuda", 89, 32)
    ext = "hsaco" if amd else "cubin"
    isa = "amdgcn" if amd else "ptx"
    base.mkdir(parents=True, exist_ok=True)
    raw = {}
    for key, data in encoder_weights(model).items():
        name = f"{key}.{data.dtype.name}"
        data.tofile(base / name)
        raw[key] = {"fichier": name, "forme": data.shape, "type": data.dtype.str}
    kernels = {}
    for stage, key in enumerate(("rgb", "middle", "head")):
        const = dict(H=h, W=w, STAGE=stage, BM=tile, RGB_OFFSET=0)
        function = encode_layer
        if stage == 0 and rgb_k32:
            function = encode_rgb_k32
            del const["STAGE"]
        sig = {arg: "constexpr" if arg in const else "*fp32" if arg == "Bias" else "*fp16"
               for arg in function.arg_names}
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(4)}
        source = ASTSource(function, sig, constexprs=const, attrs=attrs)
        program = triton.compile(source, target=target, options=dict(num_warps=4, **FINISH_OPTIONS))
        meta = program.metadata
        if meta.global_scratch_size or meta.profile_scratch_size:
            raise RuntimeError("L’encodeur exige un scratch implicite")
        binary = f"{key}.{ext}"
        (base / binary).write_bytes(program.asm[ext])
        (base / f"{key}.{isa}").write_text(program.asm[isa])
        kernels[key] = {"fichier": binary, "entree": program.name, "grille": [triton.cdiv(h * w, tile), 1, 1],
                        "threads": meta.num_warps * meta.warp_size, "partage": meta.shared, "pointeurs_utiles": 4}
    with model.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    plan = {"abi": 1, "arch": architecture, "modele_sha256": sha, "forme": [height, width],
            "poids": raw, "noyaux": kernels, "tuile": tile}
    (base / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan), flush=True)


def compare(torch, package, library, fixture, passes):
    height, width = package.shape
    with np.load(fixture) as source:
        frames = torch.from_numpy(np.ascontiguousarray(source["frames"][:6])).cuda()
        expected = [torch.from_numpy(np.ascontiguousarray(source[name])).cuda() for name in ("a", "b")]
    if frames.shape != (6, height, width):
        raise ValueError("Le paquet et les images de référence doivent avoir la même taille")
    h, w = height // 2, width // 2
    dll = c.CDLL(str(library.resolve()))
    pack = dll.rife_encode_pack
    pack.argtypes, pack.restype = [c.c_void_p] * 2, None
    native = dll.rife_encode_native
    native.argtypes = [c.c_void_p] * 5 + [c.c_int] * 3 + [c.c_void_p]
    native.restype = c.c_int
    slope = torch.full((16,), 0.20000000298023224, device="cuda", dtype=torch.float32)
    weights = []
    for i in range(4):
        dense = np.ascontiguousarray(package.host_weights[f"w{i}"].transpose(2, 0, 1))
        packed = np.empty_like(dense)
        pack(dense.ctypes.data, packed.ctypes.data)
        weights.append(torch.from_numpy(packed).cuda())

    def arena():
        return [torch.full(shape, float("nan"), device="cuda", dtype=torch.float16)
                for shape in ((h, w, 16), (h, w, 16), (height, width, 4))]

    def run(mode, image, target, snapshots=None):
        sequence = (target[0], target[1], target[0], target[2])
        for i, (key, out) in enumerate(zip(("rgb", "middle", "middle", "head"), sequence, strict=True)):
            stream = torch.cuda.current_stream().cuda_stream
            bias = package.weights[f"b{i}"]
            if mode == "cuda":
                ptrs = [t.data_ptr() for t in (image, weights[i], bias, slope, out)]
                check(native(*ptrs, h, w, (0, 1, 1, 2)[i], stream))
            else:
                package.launch(key, stream, image, package.weights[f"w{i}"], bias, out)
            if snapshots is not None:
                snapshots.append(out.clone())
            image = out

    ref, test = arena(), arena()
    checks = []
    for index in range(2):
        image = frames[3 * index:3 * index + 3]
        a, b = [], []
        run("cuda", image, ref, a)
        run("triton_aot", image, test, b)
        precision = [quality(torch, y, x) for x, y in zip(a, b, strict=True)]
        if any(p["max"] > 0.005 or p["rms"] > 0.00035 for p in precision):
            raise RuntimeError(f"Encodeur {index} : écart au CUDA {precision}")
        checks.append({"etapes": precision, "etat_final_controle_onnx_cpu": quality(torch, b[-1], expected[index])})
    print(json.dumps({"forme": [height, width], "precision": checks}), flush=True)
    if passes:
        timings = {"cuda": [], "triton_aot": []}
        image = frames[3:]
        targets = {"cuda": ref, "triton_aot": test}
        for engine in ("cuda", "triton_aot", "triton_aot", "cuda"):
            timings[engine].append(samples(torch, lambda: run(engine, image, targets[engine]), passes))
        print(json.dumps({"rejeu_abba_ms_par_image": timings}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    job = p.add_mutually_exclusive_group(required=True)
    job.add_argument("--compile", type=Path)
    job.add_argument("--paquet", type=Path)
    p.add_argument("--onnx", type=Path)
    p.add_argument("--native", type=Path)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--height", type=int, default=1088)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--tile", type=int, choices=(32, 64, 128), default=64)
    p.add_argument("--rgb-k32", action="store_true", help="Regrouper les 27 prises RGB au premier étage")
    p.add_argument("--arch", choices=("sm89", "gfx1152"), default="sm89")
    p.add_argument("--passes", type=int, default=80)
    args = p.parse_args()
    if args.compile:
        if not args.onnx or min(args.height, args.width) <= 0 or args.height % 2 or args.width % 2:
            p.error("--compile exige --onnx et des dimensions positives paires")
        compile_encoder(args.compile, args.onnx, args.arch, args.height, args.width, args.tile, rgb_k32=args.rgb_k32)
    else:
        if not args.native or not args.fixture or args.passes < 0:
            p.error("--paquet exige --native et --fixture")
        import torch
        with essai_exclusif():
            package = Package(args.paquet, torch)
            try:
                compare(torch, package, args.native, args.fixture, args.passes)
            finally:
                torch.cuda.synchronize()
                package.close()
