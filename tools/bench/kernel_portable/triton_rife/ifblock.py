"""Entrée du premier IFBlock et convolutions partagées par les IFBlocks RIFE."""
import triton
import triton.language as tl

from d1 import _attributes, _resized, _warped
from finish import _fp16


@triton.jit
def entry(Frames, A, B, X, H: tl.constexpr, W: tl.constexpr, REDUCE: tl.constexpr, TILE: tl.constexpr):
    """Six plans RGB, deux encodages HWC4, un instant et un canal nul."""
    p = tl.program_id(0) * TILE + tl.arange(0, TILE)
    c = tl.arange(0, 16)
    w: tl.constexpr = W // REDUCE
    x = REDUCE * (p % w) + REDUCE // 2 - 1
    y = REDUCE * (p // w) + REDUCE // 2 - 1
    pixel = y * W + x
    inside = (p < (H // REDUCE) * w)[:, None]
    rgb = c[None, :] < 6
    fa = (c[None, :] >= 6) & (c[None, :] < 10)
    fb = (c[None, :] >= 10) & (c[None, :] < 14)
    total = tl.full((TILE, 16), 0.0, tl.float32)
    for d in tl.static_range(4):
        idx = (pixel + d // 2 * W + d % 2)[:, None]
        raw = tl.load(Frames + c[None, :] * (H * W) + idx, inside & rgb, 0)
        a = tl.load(A + idx * 4 + c[None, :] - 6, inside & fa, 0)
        b = tl.load(B + idx * 4 + c[None, :] - 10, inside & fb, 0)
        total += tl.where(rgb, raw, tl.where(fa, a, b)).to(tl.float32)
    time = tl.load(Frames + 6 * H * W).to(tl.float32)
    tl.store(X + p[:, None] * 16 + c[None, :], tl.where(c[None, :] == 14, time, total * 0.25), inside)


@triton.jit
def _average_quad(values, TILE: tl.constexpr, CHANNELS: tl.constexpr = 16):
    # Même ordre que la colle native à quatre fils par sortie.
    quad = tl.permute(tl.reshape(values.to(tl.float32), (TILE, 2, 2, CHANNELS)), (0, 3, 1, 2))
    left, right = tl.split(quad)
    return (tl.sum(left, 2) + tl.sum(right, 2)) * 0.25


@triton.jit
def coarse_entry(Frames, A, B, Y0, Y1, Y2, X, H: tl.constexpr, W: tl.constexpr,
                 BLOCK: tl.constexpr, REDUCE: tl.constexpr, TILE: tl.constexpr,
                 ONNX_GRID: tl.constexpr = False, SECOND_SCALE: tl.constexpr = 8):
    """Colle des blocs 1 à 3. Les pointeurs des têtes non produites restent nuls."""
    RAW: tl.constexpr = TILE * 4
    CW: tl.constexpr = W // REDUCE
    CH: tl.constexpr = H // REDUCE
    i = tl.arange(0, RAW)
    p = tl.program_id(0) * TILE + i // 4
    x = p % CW * REDUCE + REDUCE // 2 - 1 + i % 2
    y = p // CW * REDUCE + REDUCE // 2 - 1 + i % 4 // 2
    inside = p < CH * CW
    c = tl.arange(0, 4)[None, :]
    flow = _resized(Y0, x[:, None], y[:, None], c, inside[:, None], H, W, 8) * 8.0
    if BLOCK >= 2:
        flow = _fp16(flow + _resized(Y1, x[:, None], y[:, None], c, inside[:, None], H, W, SECOND_SCALE)
                     * SECOND_SCALE)
    if BLOCK == 3:
        flow = _fp16(flow + _resized(Y2, x[:, None], y[:, None], c, inside[:, None], H, W, 4) * 4.0)
        previous, scale = Y2, 4
    elif BLOCK == 2:
        previous, scale = Y1, SECOND_SCALE
    else:
        previous, scale = Y0, 8
    colors = _warped(Frames, A, B, previous, x, y, flow, inside, H, W, RAW, scale, ONNX_GRID)
    extra = _attributes(previous, x, y, _fp16(flow / REDUCE), inside, H, W, RAW, scale)
    target = tl.program_id(0) * TILE + tl.arange(0, TILE)
    dst = target[:, None] * 32 + tl.arange(0, 16)[None, :]
    tl.store(X + dst, _average_quad(colors, TILE), (target < CH * CW)[:, None])
    tl.store(X + dst + 16, _average_quad(extra, TILE), (target < CH * CW)[:, None])


@triton.jit
def conv(X, Weights, Bias, Slope, Y, H: tl.constexpr, W: tl.constexpr,
         CIN: tl.constexpr, COUT: tl.constexpr, STRIDE: tl.constexpr,
         SKIP: tl.constexpr, HEAD: tl.constexpr, TILE: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    """Stencils HWC FP16, avec accumulation FP32 et tête transposée par phases."""
    p = tl.program_id(0) * TILE + tl.arange(0, TILE)
    n = tl.program_id(1) * N + tl.arange(0, N)
    k = tl.arange(0, K)
    phase = tl.program_id(2)
    px, py = phase % 2, phase // 2
    x, y = p % W, p // W
    acc = tl.full((TILE, N), 0.0, tl.float32)
    SIZE: tl.constexpr = 2 if HEAD else 3
    for i in tl.range(SIZE * SIZE * (CIN // K), num_stages=2):
        tap = i // (CIN // K)
        chan = i % (CIN // K) * K + k
        ix = x * STRIDE - 1 + tap % SIZE + px
        iy = y * STRIDE - 1 + tap // SIZE + py
        mask = (ix >= 0) & (ix < W * STRIDE) & (iy >= 0) & (iy < H * STRIDE)
        a = tl.load(X + (iy[:, None] * (W * STRIDE) + ix[:, None]) * CIN + chan[None, :],
                    mask[:, None], 0)
        b = tl.load(Weights + (((phase * SIZE * SIZE + tap) * CIN + chan[:, None]) * COUT
                              + n[None, :]))
        acc = tl.dot(a, b, acc)
    inside = (p < H * W)[:, None]
    b = tl.load(Bias + n)
    rounded = _fp16(tl.clamp(acc + b[None, :], -65504.0, 65504.0))
    if HEAD:
        dst = ((2 * y[:, None] + py) * (2 * W) + 2 * x[:, None] + px) * 56 + n[None, :]
        tl.store(Y + dst, rounded, inside & (n[None, :] < 56))
    else:
        dst = p[:, None] * COUT + n[None, :]
        slope = tl.load(Slope + n)[None, :]
        if SKIP:
            rounded = rounded + tl.load(X + dst, inside, 0).to(tl.float32)
        active = tl.where(rounded < 0, rounded * slope, rounded)
        tl.store(Y + dst, tl.clamp(active, -65504.0, 65504.0), inside)
