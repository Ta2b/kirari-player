"""Convolutions et projection d'un bloc DistilDRBA."""

import triton
import triton.language as tl


@triton.jit
def drba_body_conv(
    Image, Weights, Bias, Beta, Out, H: tl.constexpr, W: tl.constexpr, CIN: tl.constexpr,
    COUT: tl.constexpr, STRIDE: tl.constexpr, PLANAR: tl.constexpr, RESIDUAL: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    OH: tl.constexpr = triton.cdiv(H, STRIDE)
    OW: tl.constexpr = triton.cdiv(W, STRIDE)
    GROUPS: tl.constexpr = triton.cdiv(CIN, BK)
    KP: tl.constexpr = GROUPS * BK
    NP: tl.constexpr = triton.cdiv(COUT, BN) * BN
    pixel = tl.program_id(0) * BM + tl.arange(0, BM)
    y, x = pixel // OW * STRIDE, pixel % OW * STRIDE
    k = tl.arange(0, BK)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for tile in tl.range(9 * GROUPS, num_stages=2):
        tap = tile // GROUPS
        channel = k + (tile % GROUPS) * BK
        iy, ix = y + tap // 3 - 1, x + tap % 3 - 1
        pixel_in = iy * W + ix
        valid = (pixel < OH * OW) & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
        if PLANAR:
            offset = pixel_in[:, None] + channel[None, :] * H * W
        else:
            offset = pixel_in[:, None] * CIN + channel[None, :]
        a = tl.load(Image + offset, valid[:, None] & (channel[None, :] < CIN), 0.0)
        b = tl.load(Weights + (tap * KP + channel[:, None]) * NP + n[None, :])
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    value = (acc + tl.load(Bias + n)[None, :]).to(tl.float16).to(tl.float32)
    offset = pixel[:, None] * COUT + n[None, :]
    valid = (pixel[:, None] < OH * OW) & (n[None, :] < COUT)
    if RESIDUAL:
        # Arrondis des nœuds Conv, Mul et Add distincts du graphe exporté.
        beta = tl.load(Beta + n)[None, :].to(tl.float32)
        skip = tl.load(Image + offset, valid, 0.0).to(tl.float32)
        value = (skip + (value * beta).to(tl.float16).to(tl.float32)).to(tl.float16).to(tl.float32)
    tl.store(Out + offset, tl.where(value < 0.0, value * 0.2, value), valid)


@triton.jit
def drba_body_up(
    Image, Weights, Bias, Out, H: tl.constexpr, W: tl.constexpr, CIN: tl.constexpr,
    COUT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    GROUPS: tl.constexpr = triton.cdiv(CIN, BK)
    KP: tl.constexpr = GROUPS * BK
    NP: tl.constexpr = triton.cdiv(COUT, BN) * BN
    phase = tl.program_id(2)
    py, px = phase // 2, phase % 2
    pixel = tl.program_id(0) * BM + tl.arange(0, BM)
    y, x = pixel // W, pixel % W
    k = tl.arange(0, BK)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for tile in tl.range(4 * GROUPS, num_stages=2):
        tap = tile // GROUPS
        channel = k + (tile % GROUPS) * BK
        iy, ix = y + py - 1 + tap // 2, x + px - 1 + tap % 2
        valid = (pixel < H * W) & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
        offset = (iy * W + ix)[:, None] * CIN + channel[None, :]
        a = tl.load(Image + offset, valid[:, None] & (channel[None, :] < CIN), 0.0)
        filter_offset = (((phase * 4 + tap) * KP + channel[:, None]) * NP + n[None, :])
        b = tl.load(Weights + filter_offset)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    value = acc + tl.load(Bias + n)[None, :]
    output_pixel = (2 * y + py) * (2 * W) + 2 * x + px
    offset = n[None, :] * (4 * H * W) + output_pixel[:, None]
    tl.store(Out + offset, value, (pixel[:, None] < H * W) & (n[None, :] < COUT))
