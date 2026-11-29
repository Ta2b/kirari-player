"""Winograd vertical F(2,3) expérimental pour les résidus C96 de B2."""

import numpy as np
import triton
import triton.language as tl


def vertical_weights(direct):
    """Transforme les poids [prise, K, N] en [x, point, K, N]."""
    top, middle, bottom = direct.reshape(3, 3, 96, 96).astype(np.float64)
    return np.ascontiguousarray(
        np.stack((top, (top + middle + bottom) * 0.5, (top - middle + bottom) * 0.5, bottom), axis=1),
        dtype="<f2",
    )


@triton.jit
def activation_tile(Image, x, y, k, H: tl.constexpr, W: tl.constexpr):
    valid = ((x >= 0) & (x < W) & (y >= 0) & (y < H))[:, None]
    return tl.load(Image + (y * W + x)[:, None] * 96 + k[None, :], valid, 0.0)


@triton.jit
def residual_epilogue(Image, Out, convolution, bias, beta, x, y, n, H: tl.constexpr, W: tl.constexpr):
    offset = (y * W + x)[:, None] * 96 + n[None, :]
    valid = ((x < W) & (y < H))[:, None]
    skip = tl.load(Image + offset, valid, 0.0).to(tl.float32)
    conv = (convolution + bias).to(tl.float16).to(tl.float32)
    scaled = (conv * beta).to(tl.float16).to(tl.float32)
    combined = (skip + scaled).to(tl.float16).to(tl.float32)
    tl.store(Out + offset, tl.where(combined < 0.0, combined * 0.2, combined), valid)


@triton.jit
def drba_b2_vertical(
    Image, Weights, Bias, Beta, Out, H: tl.constexpr, W: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    x = tl.program_id(0) * BM + tl.arange(0, BM)
    y = tl.full((BM,), 2 * tl.program_id(2), tl.int32)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    channels = tl.arange(0, BK)
    groups: tl.constexpr = 96 // BK
    a = tl.zeros((BM, BN), tl.float32)
    b = tl.zeros((BM, BN), tl.float32)
    c = tl.zeros((BM, BN), tl.float32)
    d = tl.zeros((BM, BN), tl.float32)
    for tile in tl.range(3 * groups, num_stages=2):
        dx = tile // groups
        k = (tile % groups) * BK + channels
        x_in = x + dx - 1
        r0 = activation_tile(Image, x_in, y - 1, k, H, W)
        r1 = activation_tile(Image, x_in, y, k, H, W)
        r2 = activation_tile(Image, x_in, y + 1, k, H, W)
        r3 = activation_tile(Image, x_in, y + 2, k, H, W)
        u = Weights + ((4 * dx * 96 + k[:, None]) * 96 + n[None, :])
        a = tl.dot((r0 - r2).to(tl.float16), tl.load(u), a, out_dtype=tl.float32)
        b = tl.dot((r1 + r2).to(tl.float16), tl.load(u + 96 * 96), b, out_dtype=tl.float32)
        c = tl.dot((r2 - r1).to(tl.float16), tl.load(u + 2 * 96 * 96), c, out_dtype=tl.float32)
        d = tl.dot((r1 - r3).to(tl.float16), tl.load(u + 3 * 96 * 96), d, out_dtype=tl.float32)
    bias = tl.load(Bias + n)[None, :]
    beta = tl.load(Beta + n)[None, :].to(tl.float32)
    residual_epilogue(Image, Out, a + b + c, bias, beta, x, y, n, H, W)
    residual_epilogue(Image, Out, b - c - d, bias, beta, x, y + 1, n, H, W)


def bind_residuals(outputs, operations, weights, h, w):
    """Remplace les huit lancements expérimentaux sans refaire les autres couches."""
    from functools import partial
    import torch

    bm, bn, bk = 16, 32, 16
    grid = (triton.cdiv(w, bm), 96 // bn, triton.cdiv(h, 2))
    result = list(operations)
    for i in range(2, 10):
        weight, bias, beta = weights[i]
        matrix = [torch.as_tensor(array, device="cuda") for array in (vertical_weights(weight), bias, beta)]
        result[i] = partial(drba_b2_vertical[grid], outputs[i - 1], *matrix, outputs[i],
                            h, w, bm, bn, bk, num_warps=2, enable_fp_fusion=False)
    return result
