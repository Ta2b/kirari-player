"""Prépare D2 en partageant les prises de chaque tête sur un carré de 2×2."""
import triton
import triton.language as tl

from d1 import _axis, _grid_tap, _lerp2, _warp, _warped, _z
from finish import _fp16
from ifblock import _average_quad


@triton.jit
def _quad(Head, x, y, ch, valid, H: tl.constexpr, W: tl.constexpr,
          SCALE: tl.constexpr, TILE: tl.constexpr, CHANNELS: tl.constexpr):
    # Même voisinage pour un ancrage pair aux échelles 4 ou 8, et pour un
    # ancrage impair à l'échelle 2. Les bornes conservent cette propriété.
    x0, x1, wx0 = _axis(x, W // SCALE, SCALE)
    y0, y1, wy0 = _axis(y, H // SCALE, SCALE)
    _, _, wx1 = _axis(x + 1, W // SCALE, SCALE)
    _, _, wy1 = _axis(y + 1, H // SCALE, SCALE)
    pitch: tl.constexpr = W // (2 * SCALE)
    a = _z(Head, x0, y0, ch, valid, pitch)
    b = _z(Head, x1, y0, ch, valid, pitch)
    c = _z(Head, x0, y1, ch, valid, pitch)
    d = _z(Head, x1, y1, ch, valid, pitch)
    top = tl.join(_lerp2(a, b, c, d, wx0, wy0), _lerp2(a, b, c, d, wx1, wy0))
    bottom = tl.join(_lerp2(a, b, c, d, wx0, wy1), _lerp2(a, b, c, d, wx1, wy1))
    square = tl.permute(tl.join(top, bottom), (0, 3, 2, 1))
    return _fp16(tl.reshape(square, (4 * TILE, CHANNELS)))


@triton.jit
def d2_entry(Frames, A, B, Y0, Y1, Y2, X, H: tl.constexpr, W: tl.constexpr,
             TILE: tl.constexpr, LITE: tl.constexpr = False):
    RAW: tl.constexpr = TILE * 4
    p = tl.program_id(0) * TILE + tl.arange(0, TILE)
    x = (p % (W // 2)) * 2
    y = (p // (W // 2)) * 2
    valid = p < H * W // 4
    k = tl.arange(0, 4)[None, :]
    f0 = _quad(Y0, x[:, None], y[:, None], k, valid[:, None], H, W, 8, TILE, 4) * 8.0
    second_scale: tl.constexpr = 4 if LITE else 8
    f1 = _quad(Y1, x[:, None], y[:, None], k, valid[:, None], H, W, second_scale, TILE, 4) * second_scale
    flow = _fp16(f0 + f1)
    if LITE:
        head = Y1
    else:
        f2 = _quad(Y2, x[:, None], y[:, None], k, valid[:, None], H, W, 4, TILE, 4) * 4.0
        flow = _fp16(flow + f2)
        head = Y2

    i = tl.arange(0, RAW)
    sample = tl.program_id(0) * TILE + i // 4
    sx = 2 * (sample % (W // 2)) + i % 2
    sy = 2 * (sample // (W // 2)) + i % 4 // 2
    inside = sample < H * W // 4
    colors = _warped(Frames, A, B, head, sx, sy, flow, inside, H, W, RAW, 4, True)

    ch = tl.arange(0, 16)[None, :]
    previous = _quad(head, x[:, None], y[:, None], ch + 5, valid[:, None] & (ch < 8),
                     H, W, 4, TILE, 16)
    reduced_flow = tl.gather(_fp16(flow * 0.5), tl.broadcast_to(ch % 4, (RAW, 16)), 1)
    extra = tl.where(ch < 8, previous, tl.where(ch < 12, reduced_flow, 0)).to(tl.float16)

    dest = p[:, None] * 32 + ch
    tl.store(X + dest, _average_quad(colors, TILE), valid[:, None])
    tl.store(X + dest + 16, _average_quad(extra, TILE), valid[:, None])


@triton.jit
def _quad_flow(Y0, Y1, Y2, x, y, k, valid, H: tl.constexpr, W: tl.constexpr,
               TILE: tl.constexpr, CHANNELS: tl.constexpr, LITE: tl.constexpr):
    f0 = _quad(Y0, x, y, k, valid, H, W, 8, TILE, CHANNELS) * 8.0
    scale: tl.constexpr = 4 if LITE else 8
    f1 = _quad(Y1, x, y, k, valid, H, W, scale, TILE, CHANNELS) * scale
    flow = _fp16(f0 + f1)
    if not LITE:
        f2 = _quad(Y2, x, y, k, valid, H, W, 4, TILE, CHANNELS) * 4.0
        flow = _fp16(flow + f2)
    return flow


@triton.jit
def d2_entry_partitioned(Frames, A, B, Y0, Y1, Y2, X, H: tl.constexpr, W: tl.constexpr,
                         TILE: tl.constexpr, LITE: tl.constexpr = False):
    group = tl.program_id(1)
    p = tl.program_id(0) * TILE + tl.arange(0, TILE)
    x = (p % (W // 2)) * 2
    y = (p // (W // 2)) * 2
    valid = p < H * W // 4
    dest = X + p[:, None] * 32
    head = Y1 if LITE else Y2
    if group < 2:
        # Les deux images ont des coordonnées distinctes. Leurs quatre
        # canaux HWC sont lus ensemble et les plans RGB gardent leur pas.
        k = 2 * group + tl.arange(0, 2)[None, :]
        flow = _quad_flow(Y0, Y1, Y2, x[:, None], y[:, None], k, valid[:, None], H, W, TILE, 2, LITE)
        fx, fy = tl.split(flow)
        i = tl.arange(0, 4 * TILE)
        sample = tl.program_id(0) * TILE + i // 4
        sx = 2 * (sample % (W // 2)) + i % 2
        sy = 2 * (sample // (W // 2)) + i % 4 // 2
        inside = sample < H * W // 4
        pixel = sy * W + sx
        mx = tl.load(Frames + 7 * H * W + pixel, inside, 0).to(tl.float32)
        my = tl.load(Frames + 8 * H * W + pixel, inside, 0).to(tl.float32)
        dx = tl.load(Frames + 9 * H * W + pixel, inside, 0).to(tl.float32)
        dy = tl.load(Frames + 10 * H * W + pixel, inside, 0).to(tl.float32)
        ix, wx = _grid_tap(mx, dx, fx, W - 1)
        iy, wy = _grid_tap(my, dy, fy, H - 1)
        c = tl.arange(0, 4)[None, :]
        image = tl.where(group == 0, A, B)
        rgb = _warp(Frames + (3 * group + c) * (H * W), ix[:, None], iy[:, None],
                    wx[:, None], wy[:, None], inside[:, None] & (c < 3), H, W, 1)
        feature = _warp(image + c, ix[:, None], iy[:, None], wx[:, None], wy[:, None],
                        inside[:, None], H, W, 4)
        tl.store(dest + 3 * group + c, _average_quad(rgb.to(tl.float16), TILE, 4),
                 valid[:, None] & (c < 3))
        tl.store(dest + 6 + 4 * group + c, _average_quad(feature.to(tl.float16), TILE, 4), valid[:, None])
    else:
        # Les attributs et le flot ont leurs propres plans de sortie.
        mask = _quad(head, x[:, None], y[:, None], 4, valid[:, None], H, W, 4, TILE, 1)
        time = tl.load(Frames + 6 * H * W)
        tl.store(dest + 14, time, valid[:, None])
        tl.store(dest + 15, _average_quad(mask.to(tl.float16), TILE, 1), valid[:, None])
        a = tl.arange(0, 8)[None, :]
        previous = _quad(head, x[:, None], y[:, None], a + 5, valid[:, None], H, W, 4, TILE, 8)
        tl.store(dest + 16 + a, _average_quad(previous.to(tl.float16), TILE, 8), valid[:, None])
        c = tl.arange(0, 4)[None, :]
        full_flow = _quad_flow(Y0, Y1, Y2, x[:, None], y[:, None], c, valid[:, None], H, W, TILE, 4, LITE)
        tl.store(dest + 24 + c, _average_quad((full_flow * 0.5).to(tl.float16), TILE, 4), valid[:, None])
        tl.store(dest + 28 + c, 0.0, valid[:, None])
