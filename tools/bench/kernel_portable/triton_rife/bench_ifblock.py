"""Compile un IFBlock précoce RIFE 4.25 et vérifie le premier face à CUDA."""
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
from bench_d1 import quality, read_fixture
from bench_residual import layers
from bench_tail import Package, check, pack_weights
from finish import FINISH_OPTIONS
from ifblock import coarse_entry, conv, entry

REDUCTIONS = (8, 8, 4, 2)
WIDTHS = (192, 128, 96, 64)
ALPHA = 0.20000000298023224


def weights(model, index, channels=None):
    import onnx
    from onnx import helper, numpy_helper

    graph = onnx.load(model).graph
    nodes = {node.name: node for node in graph.node}
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    block = f"block{index}"
    if channels is None:
        channels = WIDTHS[index]
    input_channels = 15 if index == 0 else 28
    kernels = ((f"{block}.conv0.0.0", f"/{block}/conv0/conv0.0/conv0.0.0", (channels // 2, input_channels, 3, 3)),
               (f"{block}.conv0.1.0", f"/{block}/conv0/conv0.1/conv0.1.0", (channels, channels // 2, 3, 3)),
               (f"{block}.lastconv.0", f"/{block}/lastconv/lastconv.0", (channels, 52, 4, 4)))
    result = {}
    for tag, (key, label, shape) in zip(("first", "second", "head"), kernels, strict=True):
        head = tag == "head"
        op = "ConvTranspose" if head else "Conv"
        node = nodes[f"{label}/{op}"]
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        expected = {"dilations": [1, 1], "group": 1, "kernel_shape": list(shape[-2:]),
                    "pads": [1, 1, 1, 1], "strides": [2, 2]}
        if node.op_type != op or attrs != expected or list(node.input[1:]) != [key + ".weight", key + ".bias"]:
            raise ValueError(f"{key} : convolution incompatible")
        w, b = (numpy_helper.to_array(initializers[key + suffix]) for suffix in (".weight", ".bias"))
        if w.shape != shape or b.shape != (52 if head else shape[0],) or w.dtype != np.float16 or b.dtype != np.float16:
            raise ValueError(f"{key} : formes FP16 inattendues")
        if head:
            phases = np.zeros((4, 4, channels, 64), dtype="<f2")
            for phase in range(4):
                for tap in range(4):
                    y = 3 - phase // 2 - 2 * (tap // 2)
                    x = 3 - phase % 2 - 2 * (tap % 2)
                    phases[phase, tap, :, :52] = w[:, :, y, x]
            result["head_w"] = phases
            result["head_b"] = np.pad(b.astype("<f4"), (0, 12))
        else:
            act_label = label.rsplit(".", 1)[0] + ".1/LeakyRelu"
            act = nodes[act_label]
            if (act.op_type != "LeakyRelu" or list(act.input) != [node.output[0]]
                    or {a.name: helper.get_attribute_value(a) for a in act.attribute} != {"alpha": ALPHA}):
                raise ValueError(f"{act_label} : activation incompatible")
            cin = triton.cdiv(shape[1], 16) * 16
            w = np.pad(w, ((0, 0), (0, cin - shape[1]), (0, 0), (0, 0)))
            result[tag + "_w"] = w.transpose(2, 3, 1, 0).reshape(9, cin, shape[0])
            result[tag + "_b"] = b.astype("<f4")
            result[tag + "_s"] = np.full(shape[0], ALPHA, dtype="<f4")
    body = layers(model, index, channels)
    result["residual_w"] = np.stack([w.transpose(2, 3, 1, 0).reshape(9, channels, channels) for w, _, _ in body])
    result["residual_b"] = np.stack([b for _, b, _ in body])
    result["residual_s"] = np.stack([s for _, _, s in body])
    return result


def kernel_configs(index, scale, channels, height, width, *, onnx_grid=False, second_scale=8, residual_n=None):
    h, w = height // (4 * scale), width // (4 * scale)
    tile = 32
    configs = {}
    if index == 0:
        configs["entry"] = (entry, dict(H=height, W=width, REDUCE=scale, TILE=64),
                            (triton.cdiv(h * w * 16, 64), 1, 1))
    else:
        constants = dict(H=height, W=width, BLOCK=index, REDUCE=scale, TILE=16,
                         ONNX_GRID=onnx_grid, SECOND_SCALE=second_scale)
        configs["entry"] = (coarse_entry, constants, (triton.cdiv(h * w * 16, 16), 1, 1))
    for key, hh, ww, cin, cout, stride in (
            ("first", 2*h, 2*w, 16 if index == 0 else 32, channels // 2, 2),
            ("second", h, w, channels // 2, channels, 2),
            ("residual", h, w, channels, channels, 1),
            ("head", h, w, channels, 64, 1)):
        bm, bn, bk = tile, (16 if cout % 32 else 32), (16 if cin % 32 else 32)
        if key == "residual" and residual_n is not None:
            bn = residual_n
        head = key == "head"
        const = dict(H=hh, W=ww, CIN=cin, COUT=cout, STRIDE=stride, SKIP=key == "residual",
                     HEAD=head, TILE=bm, K=bk, N=bn)
        configs[key] = (conv, const, (triton.cdiv(hh*ww, bm), cout // bn, 4 if head else 1))
    return configs


def compile_package(dest, model, index, arch, height, width):
    scale, channels = REDUCTIONS[index], WIDTHS[index]
    amd = arch == "gfx1152"
    target = GPUTarget("hip", "gfx1152", 32) if amd else GPUTarget("cuda", 89, 32)
    ext = "hsaco" if amd else "cubin"
    configs = kernel_configs(index, scale, channels, height, width)
    dest.mkdir(parents=True, exist_ok=True)
    raw, manifest = {}, {}
    for name, data in weights(model, index).items():
        filename = f"{name}.{data.dtype.name}"
        data.tofile(dest / filename)
        raw[name] = {"fichier": filename, "forme": data.shape, "type": data.dtype.str}
    for name, (kernel, const, grid) in configs.items():
        sig = {arg: "constexpr" if arg in const else "*fp32" if arg in ("Bias", "Slope") else "*fp16"
               for arg in kernel.arg_names}
        ptrs = len(sig) - len(const)
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(ptrs)}
        program = triton.compile(ASTSource(kernel, sig, constexprs=const, attrs=attrs),
                                 target=target, options=dict(num_warps=4, **FINISH_OPTIONS))
        meta = program.metadata
        if meta.global_scratch_size or meta.profile_scratch_size:
            raise RuntimeError(f"{name} exige un scratch implicite")
        binary = f"{name}.{ext}"
        (dest / binary).write_bytes(program.asm[ext])
        manifest[name] = {"fichier": binary, "entree": program.name, "grille": grid,
                          "threads": meta.num_warps * meta.warp_size, "partage": meta.shared,
                          "pointeurs_utiles": ptrs}
    with model.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    info = {"abi": 1, "arch": arch, "modele_sha256": sha, "forme": [height, width], "bloc": index,
            "reduction": scale, "canaux": channels, "poids": raw, "noyaux": manifest}
    (dest / "plan.json").write_text(json.dumps(info, indent=2) + "\n")


def compare(torch, pack, library, fixture, passes):
    channels = WIDTHS[0]
    h, w = (dim // 32 for dim in pack.shape)
    frames, a, b, y0, *_ = read_fixture(torch, fixture)
    if list(frames.shape[-2:]) != pack.shape:
        raise ValueError("La paire et le paquet doivent avoir la même résolution")
    dll = c.CDLL(str(library.resolve()))
    native_pack, native_entry, native_conv = dll.rife_ifblock_pack, dll.rife_ifblock_entry, dll.rife_ifblock_conv
    native_pack.argtypes, native_pack.restype = [c.c_void_p] * 2 + [c.c_int] * 4, None
    native_entry.argtypes = [c.c_void_p] * 4 + [c.c_int] * 3 + [c.c_void_p]
    native_conv.argtypes = [c.c_void_p] * 5 + [c.c_int] * 5 + [c.c_void_p]
    host, coefficients = pack.host_weights, pack.weights
    layers = [("first", 0, None), ("second", 1, None)]
    layers.extend(("residual", 2, i) for i in range(8))
    layers.append(("head", 3, None))
    specs = []
    for key, stage, idx in layers:
        weights = host[key + "_w"]
        gpu = coefficients[key + "_w"]
        bias = coefficients[key + "_b"]
        slope = bias if stage == 3 else coefficients[key + "_s"]
        if idx is not None:
            weights, gpu, bias, slope = weights[idx], gpu[idx], bias[idx], slope[idx]
        taps, cin, cout = weights.shape[-3:]
        matrix = weights.transpose(0, 3, 1, 2) if stage == 3 else weights.transpose(2, 0, 1)
        packed = pack_weights(torch, matrix, native_pack, 4 if stage == 3 else 1, taps, cin, cout)
        specs.append((key, stage, idx, cin, cout, gpu, packed, bias, slope))
    phase_bias = coefficients["head_b"].repeat(4)

    def arena():
        return [torch.empty(shape, dtype=torch.float16, device="cuda") for shape in (
            (4*h, 4*w, 16), (2*h, 2*w, channels // 2), (h, w, channels), (h, w, channels), (2*h, 2*w, 56))]

    def run(engine, target, capture=None):
        stream = torch.cuda.current_stream().cuda_stream
        if engine == "cuda":
            check(native_entry(*(x.data_ptr() for x in (frames, a, b, target[0])), *pack.shape, REDUCTIONS[0], stream))
        else:
            pack.launch("entry", stream, frames, a, b, target[0])
        x = target[0]
        if capture is not None:
            capture.append(x.clone())
        for key, stage, idx, cin, cout, gpu, packed, bias, slope in specs:
            y = target[2 + (idx + 1) % 2] if stage == 2 else target[stage + 1]
            if engine == "cuda":
                hh, ww = (h, w) if stage == 3 else y.shape[:2]
                params = (x, packed, phase_bias if stage == 3 else bias, slope, y)
                check(native_conv(*(t.data_ptr() for t in params), hh, ww, cin, cout, stage, stream))
            else:
                pack.launch(key, stream, x, gpu, bias, slope, y)
            x = y
            if capture is not None:
                capture.append(x.clone())

    ref, trial = arena(), arena()
    aot, cuda = [], []
    run("cuda", ref, cuda)
    run("triton_aot", trial, aot)
    checks = [quality(torch, x, y) for x, y in zip(aot, cuda, strict=True)]
    onnx = quality(torch, aot[-1][..., :52].contiguous(), y0[..., :52].contiguous())
    print(json.dumps({"forme": pack.shape, "precision": checks, "tete_onnx_cpu": onnx}), flush=True)
    if checks[0]["diff_fp16"] or any(row["rms"] > 0.0005 or row["max"] > 0.008 for row in checks[1:]):
        raise RuntimeError("Le bloc dépasse les écarts admis face au CUDA FP32")
    if passes:
        timings = {"cuda": [], "triton_aot": []}
        for engine in ("cuda", "triton_aot", "triton_aot", "cuda"):
            timings[engine].append(samples(torch, lambda: run(engine, ref if engine == "cuda" else trial), passes))
        print(json.dumps({"rejeu_abba_ms": timings}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    job = p.add_mutually_exclusive_group(required=True)
    job.add_argument("--compile", type=Path)
    job.add_argument("--paquet", type=Path)
    p.add_argument("--arch", choices=("sm89", "gfx1152"), default="sm89")
    p.add_argument("--bloc", type=int, choices=range(4), default=0)
    p.add_argument("--onnx", type=Path)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--native", type=Path)
    p.add_argument("--height", type=int, default=1088)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--passes", type=int, default=80)
    args = p.parse_args()
    if args.compile:
        div = 4 * REDUCTIONS[args.bloc]
        if not args.onnx or min(args.height, args.width) <= 0 or args.height % div or args.width % div:
            p.error(f"--compile exige --onnx et des dimensions positives multiples de {div}")
        compile_package(args.compile, args.onnx, args.bloc, args.arch, args.height, args.width)
    else:
        if not args.native or not args.fixture or args.bloc != 0 or args.passes < 0:
            p.error("--paquet exige --native et --fixture et compare le bloc 0")
        if json.loads((args.paquet / "plan.json").read_text())["bloc"] != 0:
            p.error("--paquet compare le bloc 0 uniquement")
        import torch
        with essai_exclusif():
            package = Package(args.paquet, torch)
            try:
                compare(torch, package, args.native, args.fixture, args.passes)
            finally:
                torch.cuda.synchronize()
                package.close()
