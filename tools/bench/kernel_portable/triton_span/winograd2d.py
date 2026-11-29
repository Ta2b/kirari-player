"""Winograd F(2×2, 3×3). Les quatre phases verticales partagent un lot MMA."""

import numpy as np
import triton
import triton.language as tl


def transform_weights(raw):
    g = np.array([[1, 0, 0], [.5, .5, .5], [.5, -.5, .5], [0, 0, 1]])
    u = np.einsum("ay,oyxi,bx->abio", g, raw.reshape(64, 3, 3, 64), g)
    return np.ascontiguousarray(u, dtype=np.float16)


@triton.jit
def read(X, x, y, k, W: tl.constexpr, H: tl.constexpr):
    value = tl.load(X + (y[:, :, None] * W + x[None, :, None]) * 64 + k[None, None, :],
                    ((x[None, :] >= 0) & (x[None, :] < W) & (y >= 0) & (y < H))[:, :, None],
                    0.)
    return value.to(tl.float32)


@triton.jit
def vertical(X, x, y, k, W: tl.constexpr, H: tl.constexpr):
    phase = tl.arange(0, 4)
    first = tl.where(phase == 0, 0, tl.where(phase == 2, 2, 1))
    second = tl.where(phase == 2, 1, tl.where(phase == 3, 3, 2))
    top = read(X, x, y[None, :] + first[:, None], k, W, H)
    bottom = read(X, x, y[None, :] + second[:, None], k, W, H)
    return tl.where(phase[:, None, None] == 1, top + bottom, top - bottom)


@triton.jit
def finish(Y, p, x, y, n, value, bias, W: tl.constexpr, H: tl.constexpr, RELU: tl.constexpr):
    rounded = tl.clamp(value, -65504., 65504.).to(tl.float16).to(tl.float32)
    low: tl.constexpr = 0. if RELU else -65504.
    result = tl.clamp(rounded + bias[None, :], low, 65504.).to(tl.float16)
    tl.store(Y + p[:, None] * 64 + n[None, :], result, ((x < W) & (y < H))[:, None])


@triton.jit
def winograd2d(X, U, B, Y, W: tl.constexpr, H: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, RELU: tl.constexpr):
    tile_width: tl.constexpr = triton.cdiv(W, 2)
    p = (tl.program_id(0) // (64 // BN)) * BM + tl.arange(0, BM)
    y = 2 * (p // tile_width)
    x = 2 * (p % tile_width)
    n = (tl.program_id(0) % (64 // BN)) * BN + tl.arange(0, BN)
    k = tl.arange(0, 64)
    phase = tl.arange(0, 4)
    weights = U + phase[:, None, None] * 16384 + k[None, :, None] * 64 + n[None, None, :]
    left = tl.full((4, BM, BN), 0., tl.float32)
    right = tl.full((4, BM, BN), 0., tl.float32)
    v0 = vertical(X, x - 1, y - 1, k, W, H)
    v1 = vertical(X, x, y - 1, k, W, H)
    v2 = vertical(X, x + 1, y - 1, k, W, H)
    v3 = vertical(X, x + 2, y - 1, k, W, H)
    for col in tl.static_range(4):
        if col == 0:
            v = v0 - v2
        elif col == 1:
            v = v1 + v2
        elif col == 2:
            v = v2 - v1
        else:
            v = v1 - v3
        m = tl.dot(v.to(tl.float16), tl.load(weights + col * 4096),
                   out_dtype=tl.float16).to(tl.float32)
        m = tl.clamp(m, -65504., 65504.)
        if col < 3:
            left += m
        if col == 1:
            right += m
        elif col > 1:
            right -= m
    top = phase[:, None, None] < 3
    sign = tl.where(phase[:, None, None] == 0, 0., tl.where(phase[:, None, None] == 1, 1., -1.))
    bias = tl.load(B + n)
    dst = y * W + x
    finish(Y, dst, x, y, n, tl.sum(tl.where(top, left, 0.), axis=0), bias, W, H, RELU)
    finish(Y, dst + 1, x + 1, y, n, tl.sum(tl.where(top, right, 0.), axis=0), bias, W, H, RELU)
    finish(Y, dst + W, x, y + 1, n, tl.sum(sign * left, axis=0), bias, W, H, RELU)
    finish(Y, dst + W + 1, x + 1, y + 1, n, tl.sum(sign * right, axis=0), bias, W, H, RELU)
