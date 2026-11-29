#!/usr/bin/env python3
"""Resize bilinéaire demi-pixel ×4, référence directe et partage de deux rangées."""

import argparse
from pathlib import Path
import sys

import torch
import triton
import triton.language as tl
from triton.testing import do_bench_cudagraph
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "zml"))
from serie import essai_exclusif


@triton.jit
def coordinate(out, size: tl.constexpr):
    return tl.minimum(tl.maximum((out.to(tl.float32) + 0.5) * 0.25 - 0.5, 0.0), size - 1.0)


@triton.jit
def resize4(x, y, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, PAIRED: tl.constexpr,
            BLOCK: tl.constexpr):
    O_H: tl.constexpr = H * 4
    O_W: tl.constexpr = W * 4
    ROWS: tl.constexpr = O_H // 2 if PAIRED else O_H
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    px = idx % (O_W * C) // C
    ch = idx % C
    py = idx // (O_W * C)
    if PAIRED:
        py *= 2
    valid = idx < ROWS * O_W * C
    fx = coordinate(px, W)
    fy = coordinate(py, H)
    lx = fx.to(tl.int32)
    ly = fy.to(tl.int32)
    rx = tl.minimum(lx + 1, W - 1)
    ry = tl.minimum(ly + 1, H - 1)
    wx = fx - lx
    wy = fy - ly
    a = tl.load(x + (ly * W + lx) * C + ch, valid, 0).to(tl.float32)
    b = tl.load(x + (ly * W + rx) * C + ch, valid, 0).to(tl.float32)
    c = tl.load(x + (ry * W + lx) * C + ch, valid, 0).to(tl.float32)
    d = tl.load(x + (ry * W + rx) * C + ch, valid, 0).to(tl.float32)
    top = (1.0 - wx) * a + wx * b
    bottom = (1.0 - wx) * c + wx * d
    offset = (py * O_W + px) * C + ch
    even = (1.0 - wy) * top + wy * bottom
    tl.store(y + offset, tl.clamp(even, -65504.0, 65504.0), valid)
    if PAIRED:
        wy1 = coordinate(py + 1, H) - ly
        odd = (1.0 - wy1) * top + wy1 * bottom
        tl.store(y + offset + O_W * C, tl.clamp(odd, -65504.0, 65504.0), valid)


def launch(x, y, paired, block):
    h, w, c = x.shape
    items = y.numel() // (2 if paired else 1)
    resize4[(triton.cdiv(items, block),)](x, y, h, w, c, paired, block, enable_fp_fusion=False)


def check_and_bench(h, w, c):
    x = torch.randn((h, w, c), device="cuda", dtype=torch.float16)
    direct = torch.empty((h * 4, w * 4, c), device=x.device, dtype=x.dtype)
    paired = torch.empty_like(direct)
    launch(x, direct, False, 256)
    launch(x, paired, True, 256)
    if not torch.equal(direct.view(torch.int16), paired.view(torch.int16)):
        raise RuntimeError(f"{h}×{w}×{c} : le partage des rangées modifie les codes FP16")
    print(f"{h}×{w}×{c} · {direct.numel()} codes FP16 identiques", flush=True)
    for block in (128, 256, 512):
        direct_ms = do_bench_cudagraph(lambda: launch(x, direct, False, block), rep=60)
        paired_ms = do_bench_cudagraph(lambda: launch(x, paired, True, block), rep=60)
        print(f"  {block} · direct {direct_ms*1000:.2f} µs · deux rangées {paired_ms*1000:.2f} µs", flush=True)


def compile_offline(folder, shapes):
    folder.mkdir(parents=True, exist_ok=True)
    targets = ((GPUTarget("cuda", 89, 32), "sm89", "cubin"),
               (GPUTarget("hip", "gfx1152", 32), "gfx1152", "hsaco"))
    for h, w, c in shapes:
        constants = {"H": h, "W": w, "C": c, "PAIRED": True, "BLOCK": 256}
        signature = {"x": "*fp16", "y": "*fp16", **dict.fromkeys(constants, "constexpr")}
        source = ASTSource(resize4, signature, constexprs=constants)
        for target, architecture, extension in targets:
            executable = triton.compile(source, target=target, options={"enable_fp_fusion": False})
            path = folder / f"resize4-{h}x{w}x{c}-{architecture}.{extension}"
            path.write_bytes(executable.asm[extension])
            print(f"{path.name} · {path.stat().st_size} octets", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, metavar=("H", "W", "C"), action="append")
    parser.add_argument("--compile", type=Path, help="produit les noyaux CUDA et AMD hors ligne")
    args = parser.parse_args()
    shapes = args.shape or [(1, 3, 5), (7, 11, 5), (180, 320, 5), (270, 480, 5)]
    if any(d <= 0 for shape in shapes for d in shape):
        parser.error("H, W et C doivent être positifs")
    if args.compile:
        compile_offline(args.compile, shapes)
        return
    with essai_exclusif():
        torch.manual_seed(430)
        print(torch.cuda.get_device_name(), flush=True)
        for shape in shapes:
            check_and_bench(*shape)


if __name__ == "__main__":
    main()
