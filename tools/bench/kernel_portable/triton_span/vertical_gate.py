"""Winograd F(2,3) vertical et porte SPAN dans le même noyau."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def read(X, x, y, k, W: tl.constexpr, H: tl.constexpr):
    p = y * W + x
    return tl.load(X + p[:, None] * 64 + k[None, :],
                   ((x >= 0) & (x < W) & (y >= 0) & (y < H))[:, None], 0.)


@triton.jit
def interleave_pairs(a, b):
    return tl.trans(tl.interleave(tl.trans(a), tl.trans(b)))


@triton.jit
def convolution(X, U, B, W: tl.constexpr, H: tl.constexpr, BM: tl.constexpr,
                BK: tl.constexpr, STAGES: tl.constexpr, RELU: tl.constexpr,
                PAIRS: tl.constexpr = 1):
    columns: tl.constexpr = BM // PAIRS
    tiles: tl.constexpr = triton.cdiv(W, columns)
    left = (tl.program_id(0) % tiles) * columns
    row = 2 * PAIRS * (tl.program_id(0) // tiles)
    x = left + tl.arange(0, BM) // PAIRS
    y = row + 2 * (tl.arange(0, BM) % PAIRS)
    n = tl.arange(0, 64)
    kk = tl.arange(0, BK)
    a = tl.full((BM, 64), 0., tl.float16)
    b = tl.full((BM, 64), 0., tl.float16)
    c = tl.full((BM, 64), 0., tl.float16)
    d = tl.full((BM, 64), 0., tl.float16)
    for tap in tl.range(0, 3 * (64 // BK), num_stages=STAGES):
        dx = left + tl.arange(0, columns) + tap // (64 // BK) - 1
        k = (tap % (64 // BK)) * BK + kk
        d0 = read(X, dx, row - 1, k, W, H)
        d1 = read(X, dx, row, k, W, H)
        d2 = read(X, dx, row + 1, k, W, H)
        d3 = read(X, dx, row + 2, k, W, H)
        if PAIRS == 2:
            d4 = read(X, dx, row + 3, k, W, H)
            d5 = read(X, dx, row + 4, k, W, H)
            # Les lignes centrales alimentent les deux paires sans relecture globale.
            v0 = interleave_pairs(d0 - d2, d2 - d4)
            v1 = interleave_pairs(d1 + d2, d3 + d4)
            v2 = interleave_pairs(d2 - d1, d4 - d3)
            v3 = interleave_pairs(d1 - d3, d3 - d5)
        else:
            v0, v1, v2, v3 = d0 - d2, d1 + d2, d2 - d1, d1 - d3
        weights = U + tap // (64 // BK) * 16384 + k[:, None] * 64 + n[None, :]
        a = tl.dot(v0.to(tl.float16), tl.load(weights), a, out_dtype=tl.float16)
        b = tl.dot(v1.to(tl.float16), tl.load(weights + 4096), b, out_dtype=tl.float16)
        c = tl.dot(v2.to(tl.float16), tl.load(weights + 8192), c, out_dtype=tl.float16)
        d = tl.dot(v3.to(tl.float16), tl.load(weights + 12288), d, out_dtype=tl.float16)
    bias = tl.load(B + n)[None, :]
    e = finish(a.to(tl.float32) + b.to(tl.float32) + c.to(tl.float32), bias, RELU)
    f = finish(b.to(tl.float32) - c.to(tl.float32) - d.to(tl.float32), bias, RELU)
    return x, y, n, e, f


@triton.jit
def finish(value, bias, RELU: tl.constexpr):
    rounded = tl.clamp(value, -65504., 65504.).to(tl.float16).to(tl.float32)
    low: tl.constexpr = 0. if RELU else -65504.
    return tl.clamp(rounded + bias, low, 65504.).to(tl.float16)


@triton.jit
def apply_gate(Skip, dst, valid, n, residual, weights, bias, FAST: tl.constexpr):
    logits = tl.dot(residual, weights, out_dtype=tl.float16).to(tl.float32) + bias
    if FAST:
        attention = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [logits],
                                             dtype=tl.float32, is_pure=True, pack=1)
    else:
        attention = libdevice.tanh(logits)
    return ((tl.load(Skip + dst + n[None, :], valid[:, None], 0.).to(tl.float32) +
             residual.to(tl.float32)) * attention).to(tl.float16)


@triton.jit
def vertical_relu(X, U, B, Y, W: tl.constexpr, H: tl.constexpr, BM: tl.constexpr,
                  BK: tl.constexpr, STAGES: tl.constexpr, PAIRS: tl.constexpr = 1):
    x, y, n, e, f = convolution(X, U, B, W, H, BM, BK, STAGES, True, PAIRS)
    dst = (y * W + x)[:, None] * 64 + n[None, :]
    tl.store(Y + dst, e, ((x < W) & (y < H))[:, None])
    tl.store(Y + dst + W * 64, f, ((x < W) & (y + 1 < H))[:, None])


@triton.jit
def vertical_gate(X, U, B, Skip, PointWeights, PointBias, Y, W: tl.constexpr, H: tl.constexpr,
                  BM: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr, FAST: tl.constexpr,
                  PAIRS: tl.constexpr = 1):
    x, y, n, e, f = convolution(X, U, B, W, H, BM, BK, STAGES, False, PAIRS)
    dst = (y * W + x)[:, None] * 64
    weights = tl.load(PointWeights + n[:, None] + 64 * n[None, :])
    bias = tl.load(PointBias + n)[None, :]
    even = (x < W) & (y < H)
    odd = even & (y + 1 < H)
    e = apply_gate(Skip, dst, even, n, e, weights, bias, FAST)
    tl.store(Y + dst + n[None, :], e, even[:, None])
    f = apply_gate(Skip, dst + W * 64, odd, n, f, weights, bias, FAST)
    tl.store(Y + dst + W * 64 + n[None, :], f, odd[:, None])
