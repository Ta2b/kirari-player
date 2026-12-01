"""Winograd F(2×2,3×3) fusionné pour les résidus DistilDRBA C96."""

import numpy as np
import triton
import triton.language as tl

from vertical_b2 import residual_epilogue


def winograd_weights(direct):
    """Range les poids transformés en [phase y, phase x, K, N]."""
    g = np.array(((1, 0, 0), (.5, .5, .5), (.5, -.5, .5), (0, 0, 1)), dtype=np.float64)
    weights = direct.reshape(3, 3, 96, 96).astype(np.float64)
    return np.ascontiguousarray(np.einsum("ap,bq,pqkn->abkn", g, g, weights), dtype="<f2")


@triton.jit
def split_four(values, shape: tl.constexpr):
    evens, odds = tl.split(tl.reshape(values, shape + (2, 2)))
    a, c = tl.split(evens)
    b, d = tl.split(odds)
    return a, b, c, d


@triton.jit
def join_four(a, b, c, d, shape: tl.constexpr):
    return tl.reshape(tl.join(tl.join(a, c), tl.join(b, d)), shape + (4,))


@triton.jit
def input_horizontal(Image, x, y, tile, k, H: tl.constexpr, W: tl.constexpr,
                     BM: tl.constexpr, BK: tl.constexpr):
    # Une tuile de sortie démarre en (x,y). Les tuiles adjacentes se
    # partagent leurs deux colonnes centrales, sauf en fin de rangée.
    py = y[None, :] + tl.arange(0, 4)[:, None] - 1
    offset = (py * W + x[None, :])[:, :, None] * 96 + k[None, None, :]
    rows_valid = ((py >= 0) & (py < H))[:, :, None]
    a = tl.load(Image + offset - 96, rows_valid & (x[None, :, None] > 0), 0.0)
    b = tl.load(Image + offset, rows_valid, 0.0)
    ends = (tile == BM - 1) | (x == W - 2)
    next_tile = tl.broadcast_to(((tile + 1) % BM)[None, :, None], (4, BM, BK))
    tail = ends[None, :, None] & rows_valid
    c_tail = tl.load(Image + offset + 96, tail, 0.0)
    d_tail = tl.load(Image + offset + 192, tail & (x[None, :, None] < W - 2), 0.0)
    c = tl.where(ends[None, :, None], c_tail, tl.gather(a, next_tile, 1)).to(tl.float32)
    d = tl.where(ends[None, :, None], d_tail, tl.gather(b, next_tile, 1)).to(tl.float32)
    a, b = a.to(tl.float32), b.to(tl.float32)
    horizontal = join_four(a - c, b + c, c - b, b - d, (4, BM, BK))
    return split_four(tl.permute(horizontal, (1, 2, 3, 0)), (BM, BK, 4))


@triton.jit
def inverse_axis(values, shape: tl.constexpr):
    a, b, c, d = split_four(values, shape)
    return tl.join(a + b + c, b - c - d)


@triton.jit
def partial_rows(Weights, k, n, first, second, Y: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    vertical = tl.join(first, second)
    activations = tl.reshape(tl.permute(vertical, (3, 2, 0, 1)), (8, BM, BK)).to(tl.float16)
    phase = tl.arange(0, 8) + Y * 8
    weights = tl.load(Weights + (phase[:, None, None] * 96 + k[None, :, None])
                      * 96 + n[None, None, :])
    product = tl.dot(activations, weights, out_dtype=tl.float32)
    components = tl.permute(tl.reshape(product, (2, 4, BM, BN)), (2, 3, 0, 1))
    horizontal = inverse_axis(components, (BM, BN, 2))
    return tl.split(tl.permute(horizontal, (0, 1, 3, 2)))


@triton.jit
def drba_b2_winograd_fused(Image, Weights, Bias, Beta, Out, H: tl.constexpr, W: tl.constexpr,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tl.static_assert(W % 2 == 0 and 96 % BN == 0 and 96 % BK == 0)
    tile = tl.arange(0, BM)
    block = tl.program_id(0) * BM + tile
    x = 2 * (block % (W // 2))
    y = 2 * (block // (W // 2))
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    channels = tl.arange(0, BK)
    top = tl.zeros((BM, BN, 2), tl.float32)
    bottom = tl.zeros((BM, BN, 2), tl.float32)
    for chunk in tl.range(96 // BK, num_stages=1):
        k = chunk * BK + channels
        a, b, c, d = input_horizontal(Image, x, y, tile, k, H, W, BM, BK)
        row0, row1 = partial_rows(Weights, k, n, a - c, b + c, 0, BM, BN, BK)
        row2, row3 = partial_rows(Weights, k, n, c - b, b - d, 1, BM, BN, BK)
        # L'inverse est linéaire. Le faire sur chaque tranche K réduit
        # l'état persistant de seize phases aux quatre pixels de sortie.
        top = top + row0 + row1 + row2
        bottom = bottom + row1 - row2 - row3
    top_left, top_right = tl.split(top)
    bottom_left, bottom_right = tl.split(bottom)
    bias = tl.load(Bias + n)[None, :]
    beta = tl.load(Beta + n)[None, :].to(tl.float32)
    residual_epilogue(Image, Out, top_left, bias, beta, x, y, n, H, W)
    residual_epilogue(Image, Out, top_right, bias, beta, x + 1, y, n, H, W)
    residual_epilogue(Image, Out, bottom_left, bias, beta, x, y + 1, n, H, W)
    residual_epilogue(Image, Out, bottom_right, bias, beta, x + 1, y + 1, n, H, W)


WINOGRAD_OPTIONS = dict(num_warps=8, enable_fp_fusion=False)


def winograd_spec(h, w):
    bm, bn, bk = 32, 32, 16
    grid = (triton.cdiv(triton.cdiv(h, 2) * (w // 2), bm), 96 // bn, 1)
    return drba_b2_winograd_fused, grid, dict(H=h, W=w, BM=bm, BN=bn, BK=bk)
