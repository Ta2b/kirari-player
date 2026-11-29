"""D1 à deux lignes de sorties, avec cache des têtes en mémoire partagée."""
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import AMDWMMALayout
from triton.experimental.gluon.language.amd.rdna3 import wmma
from triton.experimental.gluon.language.nvidia.ampere import mma_v2


@gluon.jit
def _fp16(x):
    return x.to(gl.float16).to(gl.float32)


@gluon.jit
def _lerp(a, b, c, d, wx, wy):
    top = gl.fma(a, 1.0 - wx, b * wx)
    bottom = gl.fma(c, 1.0 - wx, d * wx)
    return gl.fma(top, 1.0 - wy, bottom * wy)


@gluon.jit
def _axis(p, delta, SIZE: gl.constexpr, SCALE: gl.constexpr):
    v = (p.to(gl.float32) + 0.5) / SCALE - 0.5 + delta
    v = gl.minimum(gl.maximum(v, 0.0), SIZE - 1)
    lo = v.to(gl.int32)
    return lo, gl.minimum(lo + 1, SIZE - 1), v - lo.to(gl.float32)


@gluon.jit
def _lift(Y, bx, by, H: gl.constexpr, W: gl.constexpr, S: gl.constexpr,
          BM: gl.constexpr, C: gl.constexpr):
    # Jusqu'à quatre cellules en hauteur, bord répété à l'interpolation.
    X: gl.constexpr = triton.next_power_of_2(BM // S + 2)
    WIDTH: gl.constexpr = W // (2 * S)
    x0 = bx // (2 * S) - 1
    y0 = by // (2 * S) - 1
    linear = gl.arange(0, 4 * X * C, layout=gl.BlockedLayout([2], [32], [4], [0]))
    cell = linear // C
    ch = linear % C
    x = x0 + cell % X
    y = y0 + cell // X
    _, xhi, _ = _axis(gl.minimum(bx + 2 * BM - 1, W - 1), 0.0, W // S, S)
    _, yhi, _ = _axis(gl.minimum(by + 3, H - 1), 0.0, H // S, S)
    valid = (x >= 0) & (x <= xhi // 2) & (y >= 0) & (y <= yhi // 2) & (ch < 56)
    values = gl.load(Y + (y * WIDTH + x) * 56 + ch, valid, 0)
    return gl.allocate_shared_memory(gl.float16, (4 * X * C,), gl.SwizzledSharedLayout(1, 1, 1, [0]), values)


@gluon.jit
def _read(cache, x, y, c, x0, y0, SIZE_X: gl.constexpr, C: gl.constexpr):
    # Les prises de lignes invalides sont masquées à la sortie. On borne
    # aussi leurs indices pour préserver les accès au tampon partagé.
    ix = gl.minimum(gl.maximum(x // 2 - x0, 0), SIZE_X - 1)
    iy = gl.minimum(gl.maximum(y // 2 - y0, 0), 3)
    offset = ((iy * SIZE_X + ix) * C + c * 4 + 2 * (y % 2) + x % 2)
    linear = gl.reshape(offset, (offset.numel,))
    values = cache.gather(linear, 0).to(gl.float32)
    return gl.convert_layout(gl.reshape(values, offset.shape), offset.type.layout)


@gluon.jit
def _enlarge(cache, x, y, c, bx, by, H: gl.constexpr, W: gl.constexpr, S: gl.constexpr,
             BM: gl.constexpr, C: gl.constexpr):
    X: gl.constexpr = triton.next_power_of_2(BM // S + 2)
    # Les indices x/y sont exprimés sur la grille Z, deux fois celle de Y.
    xlo, xhi, wx = _axis(x, 0.0, W // S, S)
    ylo, yhi, wy = _axis(y, 0.0, H // S, S)
    x0 = bx // (2 * S) - 1
    y0 = by // (2 * S) - 1
    a = _read(cache, xlo, ylo, c, x0, y0, X, C)
    b = _read(cache, xhi, ylo, c, x0, y0, X, C)
    d = _read(cache, xlo, yhi, c, x0, y0, X, C)
    e = _read(cache, xhi, yhi, c, x0, y0, X, C)
    return _fp16(_lerp(a, b, d, e, wx, wy))


@gluon.jit
def _motion(H0, H1, H2, H3, Flow, x, y, owned, bx, by,
            H: gl.constexpr, W: gl.constexpr, BM: gl.constexpr, L: gl.constexpr):
    c = gl.arange(0, 4, layout=gl.SliceLayout(0, L))[None, :]
    xv, yv = x[:, None], y[:, None]
    a = _enlarge(H0, xv, yv, c, bx, by, H, W, 8, BM, 16) * 8.0
    b = _enlarge(H1, xv, yv, c, bx, by, H, W, 8, BM, 16) * 8.0
    d = _enlarge(H2, xv, yv, c, bx, by, H, W, 4, BM, 16) * 4.0
    e = _enlarge(H3, xv, yv, c, bx, by, H, W, 2, BM, 64) * 2.0
    f = _fp16(_fp16(_fp16(a + b) + d) + e)
    gl.store(Flow + 4 * (yv * W + xv) + c, f, owned[:, None])
    return f


@gluon.jit
def _warp(P, ix, iy, fx, fy, valid, H: gl.constexpr, W: gl.constexpr, PITCH: gl.constexpr):
    x1 = gl.minimum(ix + 1, W - 1)
    y1 = gl.minimum(iy + 1, H - 1)
    a = gl.load(P + (iy * W + ix) * PITCH, valid, 0).to(gl.float32)
    b = gl.load(P + (iy * W + x1) * PITCH, valid, 0).to(gl.float32)
    d = gl.load(P + (y1 * W + ix) * PITCH, valid, 0).to(gl.float32)
    e = gl.load(P + (y1 * W + x1) * PITCH, valid, 0).to(gl.float32)
    return _fp16(_lerp(a, b, d, e, fx, fy))


@gluon.jit
def _warped(Frames, A, B, H3, x, y, flow, valid, bx, by,
            H: gl.constexpr, W: gl.constexpr, BM: gl.constexpr, L: gl.constexpr):
    PATCH: gl.constexpr = 4 * BM
    XY: gl.constexpr = gl.SliceLayout(1, L)
    flow = gl.convert_layout(flow, gl.BlockedLayout([1, 4], [32, 1], [4, 1], [0, 1]))
    xx, yy = gl.split(gl.reshape(flow, (PATCH, 2, 2)))
    xa, xb = gl.split(xx)
    ya, yb = gl.split(yy)
    xa, xb = gl.convert_layout(xa, XY), gl.convert_layout(xb, XY)
    ya, yb = gl.convert_layout(ya, XY), gl.convert_layout(yb, XY)
    ix_a, _, wx_a = _axis(x, xa, W, 1)
    ix_b, _, wx_b = _axis(x, xb, W, 1)
    iy_a, _, wy_a = _axis(y, ya, H, 1)
    iy_b, _, wy_b = _axis(y, yb, H, 1)

    c = gl.arange(0, 16, layout=gl.SliceLayout(0, L))[None, :]
    a = (c < 3) | ((c >= 6) & (c < 10))
    ix, iy = gl.where(a, ix_a[:, None], ix_b[:, None]), gl.where(a, iy_a[:, None], iy_b[:, None])
    wx, wy = gl.where(a, wx_a[:, None], wx_b[:, None]), gl.where(a, wy_a[:, None], wy_b[:, None])
    rgb = _warp(Frames + c * H * W, ix, iy, wx, wy, valid[:, None] & (c < 6), H, W, 1)
    features = _warp(gl.where(a, A, B) + (c + 2) % 4, ix, iy, wx, wy,
                     valid[:, None] & (c >= 6) & (c < 14), H, W, 4)
    mask = _enlarge(H3, x[:, None], y[:, None], 4, bx, by, H, W, 2, BM, 64)
    time = gl.load(Frames + 6 * H * W).to(gl.float32)
    v = gl.where(c < 6, rgb, gl.where(c < 14, features, gl.where(c == 14, time, mask)))
    return gl.where(valid[:, None], v, 0.0).to(gl.float16)


@gluon.jit
def _attributes(H3, x, y, flow, valid, bx, by,
                H: gl.constexpr, W: gl.constexpr, BM: gl.constexpr, L: gl.constexpr):
    c = gl.arange(0, 16, layout=gl.SliceLayout(0, L))[None, :]
    # Les huit attributs occupent les indices 5..12 du Z de la quatrième tête.
    attrs = _enlarge(H3, x[:, None], y[:, None], gl.minimum(c, 7) + 5, bx, by, H, W, 2, BM, 64)
    k = gl.full((4 * BM, 16), 0, gl.int32, L) + c % 4
    f = gl.gather(flow, k, 1)
    v = gl.where(c < 8, attrs, gl.where(c < 12, f, 0.0))
    return gl.where(valid[:, None], v, 0.0).to(gl.float16)


@gluon.jit
def _accumulate(W, row, acc, ty, PART: gl.constexpr, BM: gl.constexpr, AMD: gl.constexpr,
                MMA: gl.constexpr, K_WIDTH: gl.constexpr, L: gl.constexpr):
    m = gl.arange(0, BM, layout=gl.SliceLayout(1, L))
    k = gl.arange(0, 16, layout=gl.SliceLayout(1, L)) + PART * 16
    n = gl.arange(0, 16, layout=gl.SliceLayout(0, L))
    for tx in gl.static_range(3):
        indexes = gl.full((BM, 16), 0, gl.int32, L) + 2 * m[:, None] + tx
        left = row.gather(gl.convert_layout(indexes, gl.DotOperandLayout(0, MMA, K_WIDTH)), 0)
        right = gl.load(W + ((ty * 3 + tx) * 32 + k[:, None]) * 16 + n[None, :])
        right = gl.convert_layout(right, gl.DotOperandLayout(1, MMA, K_WIDTH))
        if AMD:
            acc = wmma(left, right, acc)
        else:
            acc = mma_v2(left, right, acc)
    return acc


@gluon.jit
def _store(Output, Bias, acc, oy, ox, OH: gl.constexpr, OW: gl.constexpr, L: gl.constexpr):
    acc = gl.convert_layout(acc, L)
    n = gl.arange(0, 16, layout=gl.SliceLayout(0, L))
    bias = gl.load(Bias + n)
    z = _fp16(gl.minimum(gl.maximum(acc + bias[None, :], -65504.0), 65504.0))
    out = gl.where(z < 0, z * 0.20000000298023224, z)
    gl.store(Output + (oy * OW + ox[:, None]) * 16 + n[None, :], out,
             (oy < OH) & (ox[:, None] < OW))


@gluon.jit
def d1_tile(Frames, A, B, Y0, Y1, Y2, Y3, Weights, Bias, Flow, Output,
            H: gl.constexpr, W: gl.constexpr, BM: gl.constexpr, AMD: gl.constexpr):
    L: gl.constexpr = gl.BlockedLayout([1, 2], [8, 4], [4, 1], [1, 0])
    if AMD:
        MMA: gl.constexpr = AMDWMMALayout(1, True, [[1, 0], [2, 0]])
        K_WIDTH: gl.constexpr = 16
    else:
        MMA: gl.constexpr = gl.NVMMADistributedLayout([2, 0], [2, 2], [16, 8])
        K_WIDTH: gl.constexpr = 2
    bx = 2 * BM * gl.program_id(0)
    by = 4 * gl.program_id(1)
    h0 = _lift(Y0, bx, by, H, W, 8, BM, 16)
    h1 = _lift(Y1, bx, by, H, W, 8, BM, 16)
    h2 = _lift(Y2, bx, by, H, W, 4, BM, 16)
    h3 = _lift(Y3, bx, by, H, W, 2, BM, 64)
    patch = gl.arange(0, 4 * BM, layout=gl.SliceLayout(1, L))
    x = bx + patch - 1
    acc0 = gl.full((BM, 16), 0.0, gl.float32, MMA)
    acc1 = gl.full((BM, 16), 0.0, gl.float32, MMA)
    row = gl.allocate_shared_memory(gl.float16, (4 * BM, 16), gl.SwizzledSharedLayout(2, 4, 2, [1, 0]))
    for ty in range(5):
        y = by + ty - 1 + gl.full((4 * BM,), 0, gl.int32, gl.SliceLayout(1, L))
        valid = (patch <= 2 * BM) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        flow = _motion(h0, h1, h2, h3, Flow, x, y, valid & (ty > 0) & (patch > 0), bx, by, H, W, BM, L)
        row.store(_warped(Frames, A, B, h3, x, y, flow, valid, bx, by, H, W, BM, L))
        if ty < 3:
            acc0 = _accumulate(Weights, row, acc0, ty, 0, BM, AMD, MMA, K_WIDTH, L)
        if ty >= 2:
            acc1 = _accumulate(Weights, row, acc1, ty - 2, 0, BM, AMD, MMA, K_WIDTH, L)
        row.store(_attributes(h3, x, y, flow, valid, bx, by, H, W, BM, L))
        if ty < 3:
            acc0 = _accumulate(Weights, row, acc0, ty, 1, BM, AMD, MMA, K_WIDTH, L)
        if ty >= 2:
            acc1 = _accumulate(Weights, row, acc1, ty - 2, 1, BM, AMD, MMA, K_WIDTH, L)
    ox = gl.program_id(0) * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, L))
    _store(Output, Bias, acc0, by // 2, ox, H // 2, W // 2, L)
    _store(Output, Bias, acc1, by // 2 + 1, ox, H // 2, W // 2, L)
