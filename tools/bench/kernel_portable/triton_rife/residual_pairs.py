"""Résidus RIFE à deux pixels horizontaux, avec partage de leur halo."""

import triton
import triton.language as tl

from finish import _fp16


@triton.jit
def load_halo(X, row, column, channels, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr):
    valid = (row >= 0) & (row < H) & (column >= 0) & (column < W)
    offset = ((row * W + column) * C)[:, None] + channels[None, :]
    return tl.load(X + offset, valid[:, None], 0.0)


@triton.jit
def _residual_pairs(X, Weights, Bias, Slope, Y, H: tl.constexpr, W: tl.constexpr,
                    C: tl.constexpr, N: tl.constexpr):
    tl.static_assert(W % 2 == 0 and C % 32 == 0)
    PAIRS: tl.constexpr = 16
    CHUNK: tl.constexpr = 32
    GROUPS: tl.constexpr = C // CHUNK
    start = tl.program_id(0) * 2 * PAIRS
    pixel = start + 2 * tl.arange(0, PAIRS)
    y, x = pixel // W, pixel % W
    n = tl.program_id(1) * N + tl.arange(0, N)
    k = tl.arange(0, CHUNK)
    even = tl.zeros((PAIRS, N), tl.float32)
    odd = tl.zeros((PAIRS, N), tl.float32)

    # Le direct parcourt chaque prise avant ses tranches K. Les paires
    # inversent ces boucles à l'intérieur d'une même ligne du filtre afin
    # de partager chacune des deux colonnes centrales du halo.
    for tile in tl.range(3 * GROUPS, num_stages=2):
        row = tile // GROUPS
        channels = (tile % GROUPS) * CHUNK + k
        iy = y + row - 1
        left = load_halo(X, iy, x - 1, channels, H, W, C)
        center = load_halo(X, iy, x, channels, H, W, C)
        right = load_halo(X, iy, x + 1, channels, H, W, C)
        far = load_halo(X, iy, x + 2, channels, H, W, C)
        weight = ((row * 3 * C + channels[:, None]) * C) + n[None, :]
        w_left = tl.load(Weights + weight)
        w_center = tl.load(Weights + weight + C * C)
        w_right = tl.load(Weights + weight + 2 * C * C)
        even = tl.dot(left, w_left, even, out_dtype=tl.float32)
        odd = tl.dot(center, w_left, odd, out_dtype=tl.float32)
        even = tl.dot(center, w_center, even, out_dtype=tl.float32)
        odd = tl.dot(right, w_center, odd, out_dtype=tl.float32)
        even = tl.dot(right, w_right, even, out_dtype=tl.float32)
        odd = tl.dot(far, w_right, odd, out_dtype=tl.float32)

    positions = start + tl.arange(0, 2 * PAIRS)
    offset = positions[:, None] * C + n[None, :]
    inside = positions[:, None] < H * W
    accum = tl.trans(tl.interleave(tl.trans(even), tl.trans(odd)))
    rounded = _fp16(tl.clamp(accum + tl.load(Bias + n)[None, :], -65504.0, 65504.0))
    summed = rounded + tl.load(X + offset, inside, 0).to(tl.float32)
    slope = tl.load(Slope + n)[None, :]
    active = tl.where(summed < 0.0, summed * slope, summed)
    tl.store(Y + offset, tl.clamp(active, -65504.0, 65504.0), inside)


@triton.jit
def rife_residual_pairs(X, Weights, Bias, Slope, Y, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr):
    _residual_pairs(X, Weights, Bias, Slope, Y, H, W, C, 32)


@triton.jit
def rife_residual_pairs_fine(X, Weights, Bias, Slope, Y, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr):
    # Les blocs fins partagent le même halo pour tous les canaux de sortie.
    tl.static_assert(C == 32 or C == 64)
    _residual_pairs(X, Weights, Bias, Slope, Y, H, W, C, C)
