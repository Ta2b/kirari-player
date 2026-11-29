"""Calcule le flot une fois, puis fusionne les warps avec la première convolution."""
import triton
import triton.language as tl

from d1 import _accumulate, _attributes, _motion, _warped
from finish import _fp16


@triton.jit
def prepare_d1_flow(Y0, Y1, Y2, Y3, Flow, H: tl.constexpr, W: tl.constexpr,
                    TILE: tl.constexpr, LITE: tl.constexpr = False):
    """Le flot HWC4 est le même tampon que celui consommé par la transposée."""
    pixel = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = pixel < H * W
    _motion(Y0, Y1, Y2, Y3, Flow, pixel % W, pixel // W, valid, valid, H, W, LITE)


@triton.jit
def d1_from_flow(Frames, FeaturesA, FeaturesB, Y3, Weights, Bias, Flow, Output,
                 H: tl.constexpr, W: tl.constexpr, BM: tl.constexpr, ONNX_GRID: tl.constexpr = False):
    """Le tampon compact HWC4 est en lecture seule. La sortie est HWC16."""
    PATCH: tl.constexpr = 4 * BM
    center_x = 2 * BM * tl.program_id(0)
    oy = tl.program_id(1)
    patch = tl.arange(0, PATCH)
    x = center_x - 1 + patch
    m = tl.arange(0, BM)
    f = tl.arange(0, 4)
    n = tl.arange(0, 16)
    acc = tl.full((BM, 16), 0.0, tl.float32)
    for ty in tl.range(0, 3, num_stages=1, loop_unroll_factor=1):
        y = 2 * oy + ty - 1 + tl.full((PATCH,), 0, tl.int32)
        valid = (patch <= 2 * BM) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        address = (y[:, None] * W + x[:, None]) * 4 + f[None, :]
        flow = tl.load(Flow + address, valid[:, None], 0).to(tl.float32)
        first = _warped(Frames, FeaturesA, FeaturesB, Y3, x, y, flow, valid, H, W, PATCH, 2, ONNX_GRID)
        acc = _accumulate(Weights, first, acc, ty, 0, BM)
        second = _attributes(Y3, x, y, flow, valid, H, W, PATCH)
        acc = _accumulate(Weights, second, acc, ty, 1, BM)
    bias = tl.load(Bias + n)
    layer = _fp16(tl.minimum(tl.maximum(acc + bias[None, :], -65504.0), 65504.0))
    layer = tl.where(layer < 0, layer * 0.20000000298023224, layer)
    ox = BM * tl.program_id(0) + m
    out = (oy * (W // 2) + ox[:, None]) * 16 + n[None, :]
    tl.store(Output + out, layer, ox[:, None] < W // 2)
