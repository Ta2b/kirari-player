"""Convolution C64 + ReLU de SPAN Balanced avec réemploi horizontal."""

import triton
import triton.language as tl

from kernels import stencil_activation


@triton.jit
def halo(X, y, x, k, W: tl.constexpr, H: tl.constexpr):
    valid = ((x >= 0) & (x < W) & (y >= 0) & (y < H))[:, None]
    return tl.load(X + (y * W + x)[:, None] * 64 + k[None, :], valid, 0.)


@triton.jit
def stencil_relu_pairs(X, F, B, Y, W: tl.constexpr, H: tl.constexpr,
                       PAIRS: tl.constexpr, STAGES: tl.constexpr):
    tl.static_assert(W % 2 == 0)
    p = 2 * (tl.program_id(0) * PAIRS + tl.arange(0, PAIRS))
    y, x = p // W, p % W
    k, n = tl.arange(0, 64), tl.arange(0, 64)
    even = tl.zeros((PAIRS, 64), tl.float16)
    odd = tl.zeros((PAIRS, 64), tl.float16)

    # Neuf prises dans l'ordre du direct, chaque produit couvrant tout K64.
    # Les deux colonnes centrales alimentent deux produits sans gather.
    for row in tl.range(3, num_stages=STAGES):
        iy = y + row - 1
        left = halo(X, iy, x - 1, k, W, H)
        center = halo(X, iy, x, k, W, H)
        right = halo(X, iy, x + 1, k, W, H)
        far = halo(X, iy, x + 2, k, W, H)
        weights = F + (row * 3 * 64 + k[:, None]) * 64 + n[None, :]
        first = tl.load(weights)
        even = tl.dot(left, first, even, out_dtype=tl.float16)
        odd = tl.dot(center, first, odd, out_dtype=tl.float16)
        second = tl.load(weights + 64 * 64)
        even = tl.dot(center, second, even, out_dtype=tl.float16)
        odd = tl.dot(right, second, odd, out_dtype=tl.float16)
        third = tl.load(weights + 2 * 64 * 64)
        even = tl.dot(right, third, even, out_dtype=tl.float16)
        odd = tl.dot(far, third, odd, out_dtype=tl.float16)

    bias = tl.load(B + n)
    offset = p[:, None] * 64 + n[None, :]
    inside = (p < W * H)[:, None]
    tl.store(Y + offset, stencil_activation(even, bias, True), inside)
    tl.store(Y + offset + 64, stencil_activation(odd, bias, True), inside)
