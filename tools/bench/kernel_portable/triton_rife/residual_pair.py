"""Deux résidus C32 à accumulation FP32 et frontière FP16 en shared memory."""
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import AMDWMMALayout
from triton.experimental.gluon.language.amd.rdna3 import wmma
from triton.experimental.gluon.language.nvidia.ampere import mma_v2


@gluon.jit
def _product(a, b, acc, AMD: gl.constexpr):
    if AMD:
        return wmma(a, b, acc)
    else:
        return mma_v2(a, b, acc)


@gluon.jit
def _activate(Acc, Center, Bias, Slope, chan, Layout: gl.constexpr):
    acc = gl.convert_layout(Acc, Layout)
    v = acc + gl.load(Bias + chan)[None, :]
    half = gl.minimum(gl.maximum(v, -65504.0), 65504.0).to(gl.float16)
    summed = half.to(gl.float32) + Center.to(gl.float32)
    slope = gl.load(Slope + chan)[None, :]
    active = gl.where(summed < 0, summed * slope, summed)
    return gl.minimum(gl.maximum(active, -65504.0), 65504.0).to(gl.float16)


@gluon.jit
def residual_c32_pair(X, WeightA, BiasA, SlopeA, WeightB, BiasB, SlopeB, Y,
                      H: gl.constexpr, W: gl.constexpr, ROWS: gl.constexpr, COLUMNS: gl.constexpr,
                      AMD: gl.constexpr):
    M: gl.constexpr = ROWS * COLUMNS
    PITCH: gl.constexpr = COLUMNS + 2
    TOUCH: gl.constexpr = (ROWS + 2) * PITCH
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
    c = gl.arange(0, 32, layout=CL)
    k = gl.arange(0, 32, layout=ML)
    ph = gl.arange(0, HALO, layout=ML)
    hx, hy = base_x + ph % PITCH - 1, base_y + ph // PITCH - 1
    real = (ph < TOUCH) & (hx >= 0) & (hx < W) & (hy >= 0) & (hy < H)
    acc_a = gl.full((HALO, 32), 0.0, gl.float32, MMA)
    for tap in range(9):
        x, y = hx + tap % 3 - 1, hy + tap // 3 - 1
        valid = real & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        a = gl.load(X + (y[:, None] * W + x[:, None]) * 32 + c[None, :], valid[:, None], 0)
        b = gl.load(WeightA + (tap * 32 + k[:, None]) * 32 + c[None, :])
        acc_a = _product(gl.convert_layout(a, ADOT), gl.convert_layout(b, BDOT), acc_a, AMD)
    skip_a = gl.load(X + (hy[:, None] * W + hx[:, None]) * 32 + c[None, :], real[:, None], 0)
    first = gl.where(real[:, None], _activate(acc_a, skip_a, BiasA, SlopeA, c, L), 0).to(gl.float16)
    shared = gl.allocate_shared_memory(gl.float16, (HALO, 32), SH, first)

    p = gl.arange(0, M, layout=ML)
    offset = gl.full((M, 32), 0, gl.int32, L) + (p // COLUMNS * PITCH + p % COLUMNS)[:, None]
    acc_b = gl.full((M, 32), 0.0, gl.float32, MMA)
    for tap in range(9):
        addresses = offset + tap // 3 * PITCH + tap % 3
        a = shared.gather(gl.convert_layout(addresses, ADOT), 0)
        b = gl.load(WeightB + (tap * 32 + k[:, None]) * 32 + c[None, :])
        acc_b = _product(a, gl.convert_layout(b, BDOT), acc_b, AMD)
    skip_b = shared.gather(offset + PITCH + 1, 0)
    second = _activate(acc_b, skip_b, BiasB, SlopeB, c, L)
    ox, oy = base_x + p % COLUMNS, base_y + p // COLUMNS
    gl.store(Y + (oy[:, None] * W + ox[:, None]) * 32 + c[None, :], second,
             ((ox < W) & (oy < H))[:, None])
