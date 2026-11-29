"""Entrée B2 expérimentale qui réutilise les activations pour les 48 sorties."""

from functools import partial

import triton
import triton.language as tl


@triton.jit
def drba_b2_ingress(Image, Weights, Bias, Beta, Out, H: tl.constexpr, W: tl.constexpr, BM: tl.constexpr):
    OH: tl.constexpr = H // 2
    OW: tl.constexpr = W // 2
    pixel = tl.program_id(0) * BM + tl.arange(0, BM)
    y, x = pixel // OW * 2, pixel % OW * 2
    lane_k = tl.arange(0, 16)
    n0 = tl.arange(0, 32)
    n1 = 32 + tl.arange(0, 16)
    low = tl.zeros((BM, 32), tl.float32)
    high = tl.zeros((BM, 16), tl.float32)
    # Les 109 canaux utiles tiennent en sept tranches K16. Les fichiers de poids
    # restent ceux de l'abaissement direct, avec K128 et N64 par prise.
    for tile in tl.range(9 * 7, num_stages=2):
        tap = tile // 7
        k = (tile % 7) * 16 + lane_k
        iy, ix = y + tap // 3 - 1, x + tap % 3 - 1
        valid = (pixel < OH * OW) & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
        source = (iy * W + ix)[:, None] + k[None, :] * (H * W)
        a = tl.load(Image + source, valid[:, None] & (k[None, :] < 109), 0.0)
        weights = Weights + (tap * 128 + k[:, None]) * 64
        low = tl.dot(a, tl.load(weights + n0[None, :]), low, out_dtype=tl.float32)
        high = tl.dot(a, tl.load(weights + n1[None, :]), high, out_dtype=tl.float32)
    low = (low + tl.load(Bias + n0)[None, :]).to(tl.float16).to(tl.float32)
    high = (high + tl.load(Bias + n1)[None, :]).to(tl.float16).to(tl.float32)
    offset = pixel[:, None] * 48
    valid = pixel[:, None] < OH * OW
    tl.store(Out + offset + n0[None, :], tl.where(low < 0.0, low * 0.2, low), valid)
    tl.store(Out + offset + n1[None, :], tl.where(high < 0.0, high * 0.2, high), valid)


def ingress_spec(h, w):
    # Avec quatre warps, 64 pixels placent les deux produits sans dupliquer de warps.
    block = 64
    grid = (triton.cdiv(h * w // 4, block), 1, 1)
    return "b2_down0", drba_b2_ingress, grid, dict(H=h, W=w, BM=block)


def bind_ingress(operations, h, w):
    """Reprend le même ABI, les mêmes pointeurs et les mêmes poids que l'entrée directe."""
    _, function, grid, constants = ingress_spec(h, w)
    candidate = partial(function[grid], *operations[0].args, **constants,
                        num_warps=4, enable_fp_fusion=False)
    return [candidate, *operations[1:]]
