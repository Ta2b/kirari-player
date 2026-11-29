"""Colle et première convolution du dernier IFBlock de RIFE 4.25 complet."""
import triton
import triton.language as tl

from finish import _fp16, _tap


@triton.jit
def _lerp2(a, b, c, d, wx, wy):
    row0 = tl.fma(a, 1.0 - wx, b * wx)
    row1 = tl.fma(c, 1.0 - wx, d * wx)
    return tl.fma(row0, 1.0 - wy, row1 * wy)


@triton.jit
def _axis(position, COUNT: tl.constexpr, SCALE: tl.constexpr):
    at = (position.to(tl.float32) + 0.5) / SCALE - 0.5
    at = tl.minimum(tl.maximum(at, 0.0), COUNT - 1)
    i0 = at.to(tl.int32)
    return i0, tl.minimum(i0 + 1, COUNT - 1), at - i0.to(tl.float32)


@triton.jit
def _z(Y, x, y, ch, valid, YW: tl.constexpr):
    offset = (y // 2 * YW + x // 2) * 56 + 4 * ch + 2 * (y % 2) + (x % 2)
    return tl.load(Y + offset, valid, 0).to(tl.float32)


@triton.jit
def _resized(Y, x, y, ch, valid, H: tl.constexpr, W: tl.constexpr, S: tl.constexpr):
    # Les sorties des blocs ont les quatre parités packées au pas 56.
    YW: tl.constexpr = W // (2 * S)
    x0, x1, wx = _axis(x, W // S, S)
    y0, y1, wy = _axis(y, H // S, S)
    return _fp16(_lerp2(_z(Y, x0, y0, ch, valid, YW), _z(Y, x1, y0, ch, valid, YW),
                        _z(Y, x0, y1, ch, valid, YW), _z(Y, x1, y1, ch, valid, YW), wx, wy))


@triton.jit
def _warp(Images, x, y, wx, wy, valid, H: tl.constexpr, W: tl.constexpr, PITCH: tl.constexpr):
    x1 = tl.minimum(x + 1, W - 1)
    y1 = tl.minimum(y + 1, H - 1)
    a = tl.load(Images + (y * W + x) * PITCH, valid, 0).to(tl.float32)
    b = tl.load(Images + (y * W + x1) * PITCH, valid, 0).to(tl.float32)
    c = tl.load(Images + (y1 * W + x) * PITCH, valid, 0).to(tl.float32)
    d = tl.load(Images + (y1 * W + x1) * PITCH, valid, 0).to(tl.float32)
    return _fp16(_lerp2(a, b, c, d, wx, wy))


@triton.jit
def _motion(Y0, Y1, Y2, Y3, Flow, x, y, valid, own, H: tl.constexpr, W: tl.constexpr,
            LITE: tl.constexpr = False):
    # On additionne dans l'ordre des blocs avec un arrondi FP16 à chaque Add.
    k = tl.arange(0, 4)[None, :]
    xv = x[:, None]
    yv = y[:, None]
    in_row = valid[:, None]
    f0 = _resized(Y0, xv, yv, k, in_row, H, W, 8) * 8.0
    second_scale: tl.constexpr = 4 if LITE else 8
    f1 = _resized(Y1, xv, yv, k, in_row, H, W, second_scale) * second_scale
    flow = _fp16(f0 + f1)
    if not LITE:
        f2 = _resized(Y2, xv, yv, k, in_row, H, W, 4) * 4.0
        flow = _fp16(flow + f2)
    head = Y2 if LITE else Y3
    last = _resized(head, xv, yv, k, in_row, H, W, 2) * 2.0
    flow = _fp16(flow + last)
    tl.store(Flow + 4 * (yv * W + xv) + k, flow, in_row & own[:, None])
    return flow


@triton.jit
def _grid_tap(mesh, step, flow, high: tl.constexpr):
    at = tl.minimum(tl.maximum((mesh + flow * step + 1.0) * (0.5 * high), 0.0), high)
    index = at.to(tl.int32)
    return index, at - index.to(tl.float32)


@triton.jit
def _warped(Frames, FeaturesA, FeaturesB, Y3, x, y, flow, valid,
            H: tl.constexpr, W: tl.constexpr, PATCH: tl.constexpr, SCALE: tl.constexpr = 2,
            ONNX_GRID: tl.constexpr = False, LOAD_MASK: tl.constexpr = True):
    # Chaque pixel ne calcule les deux coordonnées de warp qu'une fois.
    flow_x, flow_y = tl.split(tl.reshape(flow, (PATCH, 2, 2)))
    ax, bx = tl.split(flow_x)
    ay, by = tl.split(flow_y)
    if ONNX_GRID:
        # GridSample : les quatre plans normalisés ont été arrondis en FP16
        # à l'entrée du graphe. Ce biais atteint une fraction de pixel en 1080p.
        p = y * W + x
        mx = tl.load(Frames + 7 * H * W + p, valid, 0).to(tl.float32)
        my = tl.load(Frames + 8 * H * W + p, valid, 0).to(tl.float32)
        sx = tl.load(Frames + 9 * H * W + p, valid, 0).to(tl.float32)
        sy = tl.load(Frames + 10 * H * W + p, valid, 0).to(tl.float32)
        ix_a, wx_a = _grid_tap(mx, sx, ax, W - 1)
        ix_b, wx_b = _grid_tap(mx, sx, bx, W - 1)
        iy_a, wy_a = _grid_tap(my, sy, ay, H - 1)
        iy_b, wy_b = _grid_tap(my, sy, by, H - 1)
    else:
        ix_a, wx_a = _tap(x, ax, 0, W - 1)
        ix_b, wx_b = _tap(x, bx, 0, W - 1)
        iy_a, wy_a = _tap(y, ay, 0, H - 1)
        iy_b, wy_b = _tap(y, by, 0, H - 1)

    ch = tl.arange(0, 16)[None, :]
    in_row = valid[:, None]
    is_a = (ch < 3) | ((ch >= 6) & (ch < 10))
    ix = tl.where(is_a, ix_a[:, None], ix_b[:, None])
    iy = tl.where(is_a, iy_a[:, None], iy_b[:, None])
    wx = tl.where(is_a, wx_a[:, None], wx_b[:, None])
    wy = tl.where(is_a, wy_a[:, None], wy_b[:, None])
    rgb = _warp(Frames + ch * (H * W), ix, iy, wx, wy, in_row & (ch < 6), H, W, 1)
    features = _warp(tl.where(is_a, FeaturesA, FeaturesB) + (ch + 2) % 4,
                     ix, iy, wx, wy, in_row & (ch >= 6) & (ch < 14), H, W, 4)
    if LOAD_MASK:
        mask = _resized(Y3, x[:, None], y[:, None], 4, in_row, H, W, SCALE)
    else:
        mask = 0.0
    time = tl.load(Frames + 6 * H * W).to(tl.float32)
    packed = tl.where(ch < 6, rgb, tl.where(ch < 14, features, tl.where(ch == 14, time, mask)))
    return tl.where(in_row, packed, 0.0).to(tl.float16)


@triton.jit
def _attributes(Y3, x, y, flow, valid, H: tl.constexpr, W: tl.constexpr, PATCH: tl.constexpr,
                SCALE: tl.constexpr = 2):
    ch = tl.arange(0, 16)[None, :]
    in_row = valid[:, None]
    previous = _resized(Y3, x[:, None], y[:, None], ch + 5, in_row & (ch < 8), H, W, SCALE)
    flow = tl.gather(flow, tl.broadcast_to(ch % 4, (PATCH, 16)), 1)
    packed = tl.where(ch < 8, previous, tl.where(ch < 12, flow, 0.0))
    return tl.where(in_row, packed, 0.0).to(tl.float16)


@triton.jit
def _accumulate(Weights, row, acc, ty, SLICE: tl.constexpr, BM: tl.constexpr):
    m = tl.arange(0, BM)
    k = tl.arange(0, 16) + 16 * SLICE
    n = tl.arange(0, 16)
    for tx in tl.static_range(3):
        index = tl.broadcast_to((2 * m + tx)[:, None], (BM, 16))
        a = tl.gather(row, index, 0)
        b = tl.load(Weights + ((ty * 3 + tx) * 32 + k[:, None]) * 16 + n[None, :])
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def d1(Frames, FeaturesA, FeaturesB, Y0, Y1, Y2, Y3, Weights, Bias, Flow, Output,
       H: tl.constexpr, W: tl.constexpr, BM: tl.constexpr):
    """Weights[ty, tx, 32, 16], Bias[16], Flow[H,W,4], Output[H/2,W/2,16]."""
    PATCH: tl.constexpr = 4 * BM
    center_x = 2 * BM * tl.program_id(0)
    center_y = 2 * tl.program_id(1)
    patch = tl.arange(0, PATCH)
    x = center_x - 1 + patch
    m = tl.arange(0, BM)
    n = tl.arange(0, 16)
    acc = tl.full((BM, 16), 0.0, tl.float32)
    for ty in tl.range(0, 3, loop_unroll_factor=1, num_stages=1):
        y = center_y + ty - 1 + tl.full((PATCH,), 0, tl.int32)
        valid = (patch <= 2 * BM) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        own = (ty > 0) & (patch > 0) & (patch <= 2 * BM)
        flow = _motion(Y0, Y1, Y2, Y3, Flow, x, y, valid, own, H, W)
        first = _warped(Frames, FeaturesA, FeaturesB, Y3, x, y, flow, valid, H, W, PATCH)
        acc = _accumulate(Weights, first, acc, ty, 0, BM)
        second = _attributes(Y3, x, y, flow, valid, H, W, PATCH)
        acc = _accumulate(Weights, second, acc, ty, 1, BM)
    bias = tl.load(Bias + n)
    layer = _fp16(tl.minimum(tl.maximum(acc + bias[None, :], -65504.0), 65504.0))
    layer = tl.where(layer < 0, layer * 0.20000000298023224, layer)
    ox = BM * tl.program_id(0) + m
    pixel = (center_y // 2 * (W // 2) + ox[:, None]) * 16 + n[None, :]
    tl.store(Output + pixel, layer, ox[:, None] < W // 2)
