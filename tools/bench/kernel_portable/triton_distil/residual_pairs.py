"""Convolution résiduelle directe sur deux voisins horizontaux."""

from functools import partial

import triton
import triton.language as tl


@triton.jit
def load_halo(Image, row, column, channels, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr):
    valid = (row >= 0) & (row < H) & (column >= 0) & (column < W)
    offset = ((row * W + column) * C)[:, None] + channels[None, :]
    return tl.load(Image + offset, valid[:, None], 0.0)


@triton.jit
def drba_residual_pairs(Image, Weights, Bias, Beta, Out,
                        H: tl.constexpr, W: tl.constexpr, C: tl.constexpr):
    tl.static_assert(W % 2 == 0 and C % 32 == 0)
    PAIRS: tl.constexpr = 16
    CHUNK: tl.constexpr = 32
    GROUPS: tl.constexpr = C // CHUNK
    first_pixel = tl.program_id(0) * 2 * PAIRS
    pixel = first_pixel + 2 * tl.arange(0, PAIRS)
    y, x = pixel // W, pixel % W
    n = tl.program_id(1) * CHUNK + tl.arange(0, CHUNK)
    k = tl.arange(0, CHUNK)
    even = tl.zeros((PAIRS, CHUNK), tl.float32)
    odd = tl.zeros((PAIRS, CHUNK), tl.float32)

    # Trois phases du filtre horizontal pour deux pixels : les deux entrées
    # centrales servent chacune deux fois. Les accumulations restent FP32.
    for tile in tl.range(3 * GROUPS, num_stages=2):
        row = tile // GROUPS
        channels = (tile % GROUPS) * CHUNK + k
        iy = y + row - 1
        left = load_halo(Image, iy, x - 1, channels, H, W, C)
        center = load_halo(Image, iy, x, channels, H, W, C)
        right = load_halo(Image, iy, x + 1, channels, H, W, C)
        outside = load_halo(Image, iy, x + 2, channels, H, W, C)
        weight = ((row * 3 * C + channels[:, None]) * C) + n[None, :]
        w_left = tl.load(Weights + weight)
        w_center = tl.load(Weights + weight + C * C)
        w_right = tl.load(Weights + weight + 2 * C * C)
        even = tl.dot(left, w_left, even, out_dtype=tl.float32)
        odd = tl.dot(center, w_left, odd, out_dtype=tl.float32)
        even = tl.dot(center, w_center, even, out_dtype=tl.float32)
        odd = tl.dot(right, w_center, odd, out_dtype=tl.float32)
        even = tl.dot(right, w_right, even, out_dtype=tl.float32)
        odd = tl.dot(outside, w_right, odd, out_dtype=tl.float32)

    # Revenir à la disposition NHWC et aux frontières FP16 des quatre nœuds.
    positions = first_pixel + tl.arange(0, 2 * PAIRS)
    offset = positions[:, None] * C + n[None, :]
    valid = positions[:, None] < H * W
    accum = tl.trans(tl.interleave(tl.trans(even), tl.trans(odd)))
    value = (accum + tl.load(Bias + n)[None, :]).to(tl.float16).to(tl.float32)
    beta = tl.load(Beta + n)[None, :].to(tl.float32)
    scaled = (value * beta).to(tl.float16).to(tl.float32)
    skip = tl.load(Image + offset, valid, 0.0).to(tl.float32)
    combined = (skip + scaled).to(tl.float16).to(tl.float32)
    tl.store(Out + offset, tl.where(combined < 0.0, combined * 0.2, combined), valid)


def residual_pairs_spec(layer):
    if not layer.residual or layer.cin != layer.cout or layer.cin not in (128, 192):
        raise ValueError("Résidu DistilDRBA B0 ou B1 attendu")
    grid = (triton.cdiv(layer.h * layer.w, 32), layer.cout // 32, 1)
    return layer.label, drba_residual_pairs, grid, dict(H=layer.h, W=layer.w, C=layer.cin)


def bind_residual_pairs(layer, operation):
    from body_bench import OPTIONS

    _, kernel, grid, constants = residual_pairs_spec(layer)
    return partial(kernel[grid], *operation.args, **constants, **OPTIONS)


def bind_residual_pairs_plan(blocks, plan):
    paired = [
        [bind_residual_pairs(layer, op) if layer.residual else op
         for layer, op in zip(layers, operations, strict=True)]
        for layers, operations in zip(blocks[:2], plan[:2], strict=True)
    ]
    return [*paired, plan[2]]
