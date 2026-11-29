"""Résidus B2 directs, avec partage de la tuile d'activation entre 96 sorties."""

from functools import partial

import triton
import triton.language as tl


@triton.jit
def residual_store(Image, Out, accum, Bias, Beta, pixel, n, H: tl.constexpr, W: tl.constexpr):
    offset = pixel[:, None] * 96 + n[None, :]
    valid = pixel[:, None] < H * W
    value = (accum + tl.load(Bias + n)[None, :]).to(tl.float16).to(tl.float32)
    beta = tl.load(Beta + n)[None, :].to(tl.float32)
    skip = tl.load(Image + offset, valid, 0.0).to(tl.float32)
    scaled = (value * beta).to(tl.float16).to(tl.float32)
    combined = (skip + scaled).to(tl.float16).to(tl.float32)
    tl.store(Out + offset, tl.where(combined < 0.0, combined * 0.2, combined), valid)


@triton.jit
def drba_b2_residual_reuse(
    Image, Weights, Bias, Beta, Out, H: tl.constexpr, W: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):
    tk = tl.arange(0, BK)
    n0 = tl.arange(0, 64)
    n1 = 64 + tl.arange(0, 32)
    pixel = tl.program_id(0) * BM + tl.arange(0, BM)
    y, x = pixel // W, pixel % W
    lo = tl.zeros((BM, 64), tl.float32)
    hi = tl.zeros((BM, 32), tl.float32)
    chunks: tl.constexpr = 96 // BK
    for tile in tl.range(9 * chunks, num_stages=2):
        tap = tile // chunks
        k = tile % chunks * BK + tk
        iy, ix = y + tap // 3 - 1, x + tap % 3 - 1
        valid = (pixel < H * W) & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
        a = tl.load(Image + ((iy * W + ix) * 96)[:, None] + k[None, :], valid[:, None], 0.0)
        weights = Weights + (tap * 96 + k[:, None]) * 96
        lo = tl.dot(a, tl.load(weights + n0[None, :]), lo, out_dtype=tl.float32)
        hi = tl.dot(a, tl.load(weights + n1[None, :]), hi, out_dtype=tl.float32)
    residual_store(Image, Out, lo, Bias, Beta, pixel, n0, H, W)
    residual_store(Image, Out, hi, Bias, Beta, pixel, n1, H, W)


def residual_spec(h, w):
    block, channels = 64, 16
    grid = (triton.cdiv(h * w, block), 1, 1)
    return "b2_residual", drba_b2_residual_reuse, grid, dict(H=h, W=w, BM=block, BK=channels)


def bind_residual_reuse(operations, h, w):
    _, function, grid, constants = residual_spec(h, w)
    return [*operations[:2],
            *(partial(function[grid], *op.args, **constants, num_warps=4, enable_fp_fusion=False)
              for op in operations[2:10]),
            *operations[10:]]
