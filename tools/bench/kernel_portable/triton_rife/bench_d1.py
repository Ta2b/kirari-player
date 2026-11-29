"""Qualification du D1 Triton fusionné avec les poids RIFE 4.25."""
import argparse
import ctypes
import json
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from bench import essai_exclusif, samples
from d1 import d1
from finish import FINISH_OPTIONS


def compile_target(dest, target, tile, warps):
    dest.mkdir(parents=True, exist_ok=True)
    constants = {"H": 1088, "W": 1920, "BM": tile}
    signature = {name: ("constexpr" if name in constants else "*fp32" if name == "Bias" else "*fp16")
                 for name in d1.arg_names}
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(11)}
    source = ASTSource(d1, signature, constexprs=constants, attrs=attrs)
    kernel = triton.compile(source, target=target, options={"num_warps": warps, **FINISH_OPTIONS})
    for name in (("amdgcn", "hsaco") if target.backend == "hip" else ("ptx", "cubin")):
        payload = kernel.asm[name]
        path = dest / f"d1.{name}"
        if isinstance(payload, bytes):
            path.write_bytes(payload)
        else:
            path.write_text(payload)
    if kernel.metadata.global_scratch_size or kernel.metadata.profile_scratch_size:
        raise RuntimeError("Le plan D1 utilise un espace de travail implicite")
    print(kernel.metadata)


def load_weights(torch, path, pack):
    import onnx
    from onnx import numpy_helper

    model = onnx.load(path)
    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    name = "block4.conv0.0.0"
    w = numpy_helper.to_array(initializers[name + ".weight"]).copy()
    bias = numpy_helper.to_array(initializers[name + ".bias"]).copy()
    if w.shape != (16, 28, 3, 3) or bias.shape != (16,) or str(w.dtype) != "float16":
        raise ValueError("Poids de la première convolution 16×28 de l'IFBlock attendus")
    weight = torch.nn.functional.pad(torch.from_numpy(w), (0, 0, 0, 0, 0, 4))
    native_layout = weight.permute(0, 2, 3, 1).contiguous()
    native_weights = torch.empty_like(native_layout)
    pack(native_layout.data_ptr(), native_weights.data_ptr())
    triton_weights = weight.permute(2, 3, 1, 0).contiguous().cuda()
    return triton_weights, native_weights.cuda(), torch.from_numpy(bias).float().cuda()


def make_inputs(torch, height, width):
    gen = torch.Generator().manual_seed(4245)
    frames = torch.rand((7, height, width), generator=gen, dtype=torch.float16)
    frames[6].fill_(0.375)
    features = [torch.randn((height, width, 4), generator=gen, dtype=torch.float16) for _ in range(2)]
    heads = []
    for scale in (8, 8, 4, 2):
        grid = (height // (2 * scale), width // (2 * scale))
        y = torch.randn((*grid, 56), generator=gen, dtype=torch.float16) * 0.125
        y[..., 0:16] *= 3.0
        heads.append(y)
    return [x.cuda() for x in (frames, *features, *heads)]


def quality(torch, x, ref):
    if not bool(torch.isfinite(x).all()):
        raise RuntimeError("Sortie Triton non finie")
    diff = x.float() - ref.float()
    return {"diff_fp16": int(torch.count_nonzero(x.view(torch.int16) != ref.contiguous().view(torch.int16))),
            "max": float(diff.abs().max()), "rms": float(diff.square().mean().sqrt()), "valeurs": x.numel()}


def verify_case(torch, native, weights, inputs, tile, warps, bench, source):
    height, width = inputs[0].shape[-2:]
    triton_weights, native_weights, bias = weights
    slope = torch.full((16,), 0.20000000298023224, device="cuda", dtype=torch.float32)
    flow = torch.full((height, width, 4), float("nan"), device="cuda", dtype=torch.float16)
    layer = torch.full((height // 2, width // 2, 16), float("nan"), device="cuda", dtype=torch.float16)
    flow_ref = torch.full_like(flow, float("nan"))
    layer_ref = torch.full_like(layer, float("nan"))

    def fused():
        return d1[(triton.cdiv(width // 2, tile), height // 2)](
            *inputs, triton_weights, bias, flow, layer, height, width, tile,
            num_warps=warps, **FINISH_OPTIONS)

    def reference():
        pointers = [tensor.data_ptr() for tensor in (*inputs, native_weights, bias, slope, flow_ref, layer_ref)]
        err = native(*pointers, height, width, torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f"pick_glue CUDA a échoué ({err})")

    reference()
    compiled = fused()
    torch.cuda.synchronize()
    check_flow = quality(torch, flow, flow_ref)
    check_layer = quality(torch, layer, layer_ref)
    if check_flow["diff_fp16"] or check_layer["max"] > 0.008 or check_layer["rms"] > 0.0005:
        raise RuntimeError(f"D1 {height}×{width} : flot {check_flow}, couche {check_layer}")
    results = {"forme": [height, width], "source": source, "flot": check_flow, "activation": check_layer,
               "tuile": tile, "warps": warps, "registres": compiled.n_regs, "spills": compiled.n_spills}
    if bench:
        times = {"cuda_fusion": [], "triton_fusion": []}
        configs = (("cuda_fusion", reference), ("triton_fusion", fused))
        for label, call in (*configs, *configs[::-1]):
            times[label].append(samples(torch, call, bench))
        results["rejeu_abba_ms"] = times
    print(json.dumps(results), flush=True)


def read_fixture(torch, path):
    import numpy as np

    with np.load(path) as data:
        buffers = [np.ascontiguousarray(data[name]) for name in ("frames", "a", "b", "y0", "y1", "y2", "y3")]
    height, width = buffers[0].shape[-2:]
    if height % 16 or width % 16 or height < 16 or width < 16:
        raise ValueError("La taille de la paire doit être un multiple de 16")
    shapes = [(7, height, width), *((height, width, 4),) * 2]
    shapes.extend((height // (2 * scale), width // (2 * scale), 56) for scale in (8, 8, 4, 2))
    if any(buffer.shape != shape or buffer.dtype != np.float16
           for buffer, shape in zip(buffers, shapes, strict=True)):
        raise ValueError("Tenseurs FP16 de la paire de forme inattendue")
    return [torch.from_numpy(buffer).cuda() for buffer in buffers]


def compare(native, onnx, tile, warps, bench, fixture):
    import torch

    library = ctypes.CDLL(str(native.resolve()))
    run = library.rife_d1_native
    run.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    run.restype = ctypes.c_int
    pack = library.rife_d1_pack_native
    pack.argtypes = [ctypes.c_void_p] * 2
    pack.restype = None
    params = load_weights(torch, onnx, pack)
    for h, w in ((32, 48), (80, 112), (1088, 1920)):
        verify_case(torch, run, params, make_inputs(torch, h, w), tile, warps,
                    bench if h == 1088 else 0, "synthetique")
    if fixture:
        verify_case(torch, run, params, read_fixture(torch, fixture), tile, warps,
                    bench, str(fixture))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    job = parser.add_mutually_exclusive_group(required=True)
    job.add_argument("--native", type=Path)
    job.add_argument("--compile-amd", type=Path)
    job.add_argument("--compile-cuda", type=Path)
    parser.add_argument("--onnx", type=Path)
    parser.add_argument("--fixture", type=Path, help="NPZ contenant les sept entrées du D1")
    parser.add_argument("--tile", type=int, choices=(16, 32, 64), default=16)
    parser.add_argument("--warps", type=int, choices=(4, 8), default=4)
    parser.add_argument("--bench", type=int, default=0)
    args = parser.parse_args()
    if (args.native and not args.onnx) or args.bench < 0:
        parser.error("--native nécessite --onnx et --bench doit être positif ou nul")
    if args.compile_amd:
        compile_target(args.compile_amd, GPUTarget("hip", "gfx1152", 32), args.tile, args.warps)
    elif args.compile_cuda:
        compile_target(args.compile_cuda, GPUTarget("cuda", 89, 32), args.tile, args.warps)
    else:
        with essai_exclusif():
            compare(args.native, args.onnx, args.tile, args.warps, args.bench, args.fixture)
