"""Entrée déformée HWC28, puis convolution de descente du dernier IFBlock."""
import triton
import triton.language as tl

from d1 import _attributes, _warped
from finish import _fp16


@triton.jit
def _prepare(Frames, FeaturesA, FeaturesB, Y3, Flow, Output, p, local, valid,
             H: tl.constexpr, W: tl.constexpr, TILE: tl.constexpr):
    x, y = p % W, p // W
    c = tl.arange(0, 16)
    flow = tl.load(Flow + p[:, None] * 4 + tl.arange(0, 4)[None, :], valid[:, None], 0)
    flow = flow.to(tl.float32)
    colors = _warped(Frames, FeaturesA, FeaturesB, Y3, x, y, flow, valid, H, W, TILE, 2, True)
    other = _attributes(Y3, x, y, flow, valid, H, W, TILE)
    pixel = local[:, None] * 28 + c[None, :]
    tl.store(Output + pixel, colors, valid[:, None])
    tl.store(Output + pixel + 16, other, valid[:, None] & (c[None, :] < 12))


@triton.jit
def prepare_d1_input(Frames, FeaturesA, FeaturesB, Y3, Flow, Output,
                     H: tl.constexpr, W: tl.constexpr, TILE: tl.constexpr):
    p = tl.program_id(0) * TILE + tl.arange(0, TILE)
    _prepare(Frames, FeaturesA, FeaturesB, Y3, Flow, Output, p, p, p < H * W, H, W, TILE)


@triton.jit
def _convolute(Input, Weights, Bias, Output, p, valid, origin,
               H: tl.constexpr, W: tl.constexpr, TILE: tl.constexpr):
    n = tl.arange(0, 16)
    lane = tl.arange(0, 16)
    result = tl.full((TILE, 16), 0.0, tl.float32)
    # Pour chaque rangée, la variante fusionnée traite les canaux 0–15
    # des trois prises, puis les canaux 16–31 des mêmes prises.
    for step in tl.range(18, num_stages=2):
        row, col = step // 6, step % 3
        k = lane + 16 * ((step // 3) % 2)
        x, y = 2 * (p % (W // 2)) + col - 1, 2 * (p // (W // 2)) + row - 1
        inside = valid & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        a = tl.load(Input + ((y - origin) * W + x)[:, None] * 28 + k[None, :],
                    inside[:, None] & (k[None, :] < 28), 0)
        b = tl.load(Weights + (((row * 3 + col) * 32 + k[:, None]) * 16 + n[None, :]))
        result = tl.dot(a, b, result)
    value = _fp16(tl.clamp(result + tl.load(Bias + n)[None, :], -65504.0, 65504.0))
    active = tl.where(value < 0, value * 0.20000000298023224, value)
    tl.store(Output + p[:, None] * 16 + n[None, :], active, valid[:, None])


@triton.jit
def convolute_d1_input(Input, Weights, Bias, Output, H: tl.constexpr, W: tl.constexpr, TILE: tl.constexpr):
    p = tl.program_id(0) * TILE + tl.arange(0, TILE)
    _convolute(Input, Weights, Bias, Output, p, p < H * W // 4, 0, H, W, TILE)


@triton.jit
def prepare_d1_stripe(Frames, FeaturesA, FeaturesB, Y3, Flow, Row, Output,
                      H: tl.constexpr, W: tl.constexpr, TILE: tl.constexpr, ROWS: tl.constexpr):
    # En pas 2, seul le côté supérieur nécessite une rangée de halo.
    local = tl.program_id(0) * TILE + tl.arange(0, TILE)
    p = (tl.load(Row).to(tl.int32) - 1) * W + local
    valid = (local < (ROWS + 1) * W) & (p >= 0) & (p < H * W)
    _prepare(Frames, FeaturesA, FeaturesB, Y3, Flow, Output, p, local, valid, H, W, TILE)


@triton.jit
def convolute_d1_stripe(Input, Weights, Bias, Row, Output,
                        H: tl.constexpr, W: tl.constexpr, TILE: tl.constexpr, ROWS: tl.constexpr):
    top = tl.load(Row).to(tl.int32)
    local = tl.program_id(0) * TILE + tl.arange(0, TILE)
    p = top * (W // 4) + local
    _convolute(Input, Weights, Bias, Output, p, (local < ROWS * W // 4) & (p < H * W // 4),
               top - 1, H, W, TILE)
