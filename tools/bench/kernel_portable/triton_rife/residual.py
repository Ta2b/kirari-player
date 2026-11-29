"""ResConv C32 du dernier IFBlock, avec le résiduel et LeakyReLU dans l'épilogue."""
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import AMDWMMALayout
from triton.experimental.gluon.language.amd.rdna3 import wmma
from triton.experimental.gluon.language.nvidia.ampere import mma_v2


@triton.jit
def _tap(X, Weights, acc, px, py, c, t, H: tl.constexpr, W: tl.constexpr):
    x = px + t % 3 - 1
    y = py + t // 3 - 1
    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    a = tl.load(X + (y[:, None] * W + x[:, None]) * 32 + c[None, :], valid[:, None], 0)
    b = tl.load(Weights + (t * 32 + c[:, None]) * 32 + c[None, :])
    return tl.dot(a, b, acc)


@triton.jit
def residual_c32(X, Weights, Bias, Slope, Y, H: tl.constexpr, W: tl.constexpr,
                 TILE: tl.constexpr):
    """Entrée et sortie HWC32, poids FP16 [9,32,32], biais et pente FP32."""
    p = tl.program_id(0) * TILE + tl.arange(0, TILE)
    c = tl.arange(0, 32)
    py, px = p // W, p % W
    acc = tl.full((TILE, 32), 0.0, tl.float32)
    for t in tl.range(0, 4, num_stages=2):
        acc = _tap(X, Weights, acc, px, py, c, t, H, W)

    address = p[:, None] * 32 + c[None, :]
    center = tl.load(X + address, (p < H * W)[:, None], 0)
    weight = tl.load(Weights + (4 * 32 + c[:, None]) * 32 + c[None, :])
    acc = tl.dot(center, weight, acc)
    for t in tl.range(5, 9, num_stages=2):
        acc = _tap(X, Weights, acc, px, py, c, t, H, W)

    bias = tl.load(Bias + c)
    slope = tl.load(Slope + c)
    rounded = tl.minimum(tl.maximum(acc + bias[None, :], -65504.0), 65504.0).to(tl.float16)
    summed = rounded.to(tl.float32) + center.to(tl.float32)
    active = tl.where(summed < 0, summed * slope[None, :], summed)
    out = tl.minimum(tl.maximum(active, -65504.0), 65504.0)
    tl.store(Y + address, out, (p < H * W)[:, None])


@gluon.jit
def _mma_tile(X, Weights, Bias, Slope, Y, H: gl.constexpr, W: gl.constexpr,
              ROWS: gl.constexpr, COLUMNS: gl.constexpr, AMD: gl.constexpr):
    M: gl.constexpr = ROWS * COLUMNS
    STRIDE: gl.constexpr = COLUMNS + 2
    TOUCH: gl.constexpr = (ROWS + 2) * STRIDE
    HALO: gl.constexpr = triton.next_power_of_2(TOUCH)
    L: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    ML: gl.constexpr = gl.SliceLayout(1, L)
    CL: gl.constexpr = gl.SliceLayout(0, L)
    SH: gl.constexpr = gl.SwizzledSharedLayout(4, 1, 4, [1, 0])
    if AMD:
        MMA: gl.constexpr = AMDWMMALayout(1, True, [[1, 0], [2, 0]])
        KW: gl.constexpr = 16
    else:
        MMA: gl.constexpr = gl.NVMMADistributedLayout([2, 0], [4, 1], [16, 8])
        KW: gl.constexpr = 2
    ADOT: gl.constexpr = gl.DotOperandLayout(0, MMA, KW)
    BDOT: gl.constexpr = gl.DotOperandLayout(1, MMA, KW)

    base_x = gl.program_id(0) * COLUMNS
    base_y = gl.program_id(1) * ROWS
    chan = gl.arange(0, 32, layout=CL)
    phalo = gl.arange(0, HALO, layout=ML)
    x = base_x + phalo % STRIDE - 1
    y = base_y + phalo // STRIDE - 1
    pred = (phalo < TOUCH) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    data = gl.load(X + (y[:, None] * W + x[:, None]) * 32 + chan[None, :], pred[:, None], 0)
    shared = gl.allocate_shared_memory(gl.float16, (HALO, 32), SH, data)

    p = gl.arange(0, M, layout=ML)
    offset = gl.full((M, 32), 0, gl.int32, L) + (p // COLUMNS * STRIDE + p % COLUMNS)[:, None]
    input_channel = gl.arange(0, 32, layout=ML)
    acc = gl.full((M, 32), 0.0, gl.float32, MMA)
    for tap in range(9):
        addresses = offset + tap // 3 * STRIDE + tap % 3
        a = shared.gather(gl.convert_layout(addresses, ADOT), 0)
        b = gl.load(Weights + (tap * 32 + input_channel[:, None]) * 32 + chan[None, :])
        b = gl.convert_layout(b, BDOT)
        if AMD:
            acc = wmma(a, b, acc)
        else:
            acc = mma_v2(a, b, acc)

    # Le pixel du résiduel est déjà dans le halo, y compris au bord de la tuile.
    skip = shared.gather(offset + STRIDE + 1, 0).to(gl.float32)
    bias = gl.load(Bias + chan)
    slope = gl.load(Slope + chan)
    value = gl.convert_layout(acc, L) + bias[None, :]
    rounded = gl.minimum(gl.maximum(value, -65504.0), 65504.0).to(gl.float16)
    summed = rounded.to(gl.float32) + skip
    active = gl.where(summed < 0, summed * slope[None, :], summed)
    result = gl.minimum(gl.maximum(active, -65504.0), 65504.0)
    ox, oy = base_x + p % COLUMNS, base_y + p // COLUMNS
    gl.store(Y + (oy[:, None] * W + ox[:, None]) * 32 + chan[None, :], result,
             ((ox < W) & (oy < H))[:, None])


@gluon.jit
def residual_c32_halo(X, Weights, Bias, Slope, Y, H: gl.constexpr, W: gl.constexpr,
                      ROWS: gl.constexpr, COLUMNS: gl.constexpr, AMD: gl.constexpr):
    _mma_tile(X, Weights, Bias, Slope, Y, H, W, ROWS, COLUMNS, AMD)
