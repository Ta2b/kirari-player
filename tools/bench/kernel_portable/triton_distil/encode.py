"""Encodeur DistilDRBA v2 lite par lot de trois images."""

import triton
import triton.language as tl


@triton.jit
def encode_conv(
    Image, Weights, Bias, Out, H: tl.constexpr, W: tl.constexpr, CHANNELS: tl.constexpr,
    STRIDE: tl.constexpr, BLOCK: tl.constexpr,
):
    OH: tl.constexpr = H // STRIDE
    OW: tl.constexpr = W // STRIDE
    batch = tl.program_id(1)
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y, x = pixel // OW * STRIDE, pixel % OW * STRIDE
    k = tl.arange(0, 16)
    n = tl.arange(0, 16)
    acc = tl.full((BLOCK, 16), 0.0, tl.float32)
    for tap in tl.range(9, num_stages=2):
        iy, ix = y + (tap // 3) - 1, x + tap % 3 - 1
        valid = (pixel < OH * OW) & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
        if CHANNELS == 3:
            # L'entrée est NCHW, les treize canaux de rembourrage sont nuls.
            offset = (batch * 3 + k[None, :]) * H * W + (iy * W + ix)[:, None]
            a = tl.load(Image + offset, valid[:, None] & (k[None, :] < 3), 0.0)
        else:
            offset = ((batch * H + iy) * W + ix)[:, None] * 16 + k[None, :]
            a = tl.load(Image + offset, valid[:, None], 0.0)
        b = tl.load(Weights + (tap * 16 + k[:, None]) * 16 + n[None, :])
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    value = (acc + tl.load(Bias + n)[None, :]).to(tl.float16).to(tl.float32)
    activated = tl.where(value < 0.0, value * 0.2, value)
    tl.store(Out + (batch * OH * OW + pixel[:, None]) * 16 + n[None, :],
             activated, pixel[:, None] < OH * OW)


@triton.jit
def encode_transpose(Image, Weights, Bias, Out, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    batch, phase = tl.program_id(1), tl.program_id(2)
    py, px = phase // 2, phase % 2
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y, x = pixel // W, pixel % W
    k = tl.arange(0, 16)
    n = tl.arange(0, 16)
    acc = tl.full((BLOCK, 16), 0.0, tl.float32)
    # Une transposée 4×4 à pas 2 utilise quatre prises 2×2 par phase de sortie.
    for tap in tl.range(4, num_stages=2):
        iy, ix = y + py - 1 + tap // 2, x + px - 1 + tap % 2
        valid = (pixel < H * W) & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
        offset = ((batch * H + iy) * W + ix)[:, None] * 16 + k[None, :]
        a = tl.load(Image + offset, valid[:, None], 0.0)
        b = tl.load(Weights + ((phase * 4 + tap) * 16 + k[:, None]) * 16 + n[None, :])
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    value = acc + tl.load(Bias + n)[None, :]
    output_pixel = (2 * y + py) * (2 * W) + 2 * x + px
    offset = (batch * 16 + n[None, :]) * (4 * H * W) + output_pixel[:, None]
    tl.store(Out + offset, value, pixel[:, None] < H * W)


@triton.jit
def phase_tile(Image, batch, iy, ix, k, H: tl.constexpr, W: tl.constexpr):
    valid = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
    offset = ((batch * H + iy) * W + ix)[:, None] * 16 + k[None, :]
    return tl.load(Image + offset, valid[:, None], 0.0)


@triton.jit
def encode_transpose_pairs(Image, Weights, Bias, Out, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    batch, py = tl.program_id(2) // 2, tl.program_id(2) % 2
    y = tl.program_id(1)
    first_x = tl.program_id(0) * BLOCK
    x = first_x + tl.arange(0, BLOCK)
    k = tl.arange(0, 16)
    n = tl.arange(0, 16)
    even = tl.full((BLOCK, 16), 0.0, tl.float32)
    odd = tl.full((BLOCK, 16), 0.0, tl.float32)
    for dy in tl.static_range(2):
        iy = y + py - 1 + dy
        left = phase_tile(Image, batch, iy, x - 1, k, H, W)
        center = phase_tile(Image, batch, iy, x, k, H, W)
        right = phase_tile(Image, batch, iy, x + 1, k, H, W)
        offset = ((py * 8 + 2 * dy) * 16 + k[:, None]) * 16 + n[None, :]
        even = tl.dot(left, tl.load(Weights + offset), even, out_dtype=tl.float32)
        odd = tl.dot(center, tl.load(Weights + offset + 4 * 16 * 16), odd, out_dtype=tl.float32)
        even = tl.dot(center, tl.load(Weights + offset + 16 * 16), even, out_dtype=tl.float32)
        odd = tl.dot(right, tl.load(Weights + offset + 5 * 16 * 16), odd, out_dtype=tl.float32)
    bias = tl.load(Bias + n)[None, :]
    # Les deux phases horizontales écrivent ensemble des pixels contigus dans chaque plan.
    v_even = tl.trans((even + bias).to(tl.float16))
    v_odd = tl.trans((odd + bias).to(tl.float16))
    values = tl.interleave(v_even, v_odd)
    output_x = 2 * first_x + tl.arange(0, 2 * BLOCK)
    output_y = 2 * y + py
    offset = (batch * 16 + n[:, None]) * (4 * H * W) + output_y * (2 * W) + output_x[None, :]
    tl.store(Out + offset, values, output_x[None, :] < 2 * W)
