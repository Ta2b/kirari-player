"""Dernier étage de DistilDRBA v2 lite, à partir des 20 plans de mouvement."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def half_round(value):
    return value.to(tl.float16).to(tl.float32)


@triton.jit
def axis(pixel, size: tl.constexpr, scale: tl.constexpr):
    position = tl.fma(pixel.to(tl.float32) + 0.5, 1.0 / scale, -0.5)
    return tl.clamp(position, 0.0, float(size - 1))


@triton.jit
def bilinear(samples, wx, wy):
    a, b, c, d = samples
    # Contraction FP32 du noyau natif. Le produit du voisin droit est arrondi avant la FMA.
    upper = tl.fma(a, 1.0 - wx, b * wx)
    lower = tl.fma(c, 1.0 - wx, d * wx)
    return tl.fma(upper, 1.0 - wy, lower * wy)


@triton.jit
def head_value(Head, c: tl.constexpr, y, x, ZH: tl.constexpr, ZW: tl.constexpr, PITCH: tl.constexpr, valid):
    channel = 4 * c + 2 * (y % 2) + x % 2
    pixel = (y // 2) * (ZW // 2) + x // 2
    if PITCH:
        offset = pixel * PITCH + channel
    else:
        offset = channel * (ZH // 2) * (ZW // 2) + pixel
    return tl.load(Head + offset, valid, 0.0).to(tl.float32)


@triton.jit
def head_samples(Head, c: tl.constexpr, y0, y1, x0, x1, ZH: tl.constexpr, ZW: tl.constexpr, PITCH: tl.constexpr, valid):
    return (
        head_value(Head, c, y0, x0, ZH, ZW, PITCH, valid),
        head_value(Head, c, y0, x1, ZH, ZW, PITCH, valid),
        head_value(Head, c, y1, x0, ZH, ZW, PITCH, valid),
        head_value(Head, c, y1, x1, ZH, ZW, PITCH, valid),
    )


@triton.jit
def decode(value, c: tl.constexpr, S: tl.constexpr):
    value = half_round(value)
    if c == 4:
        return half_round(tl.div_rn(1.0, 1.0 + libdevice.exp(-value)))
    return half_round(value * S)


@triton.jit
def finish_motion(
    Head, Flow, Mask, H: tl.constexpr, W: tl.constexpr, S: tl.constexpr,
    PITCH: tl.constexpr, BLOCK: tl.constexpr,
):
    tl.static_assert(S % 4 == 0 and H % (2 * S) == 0 and W % (2 * S) == 0)
    tl.static_assert(PITCH == 0 or PITCH >= 20)
    ZH: tl.constexpr = H // S
    ZW: tl.constexpr = W // S
    lane = tl.arange(0, BLOCK)
    pair = tl.program_id(0) * BLOCK + lane
    valid = pair < W * (H // 2)
    x, y = pair % W, (pair // W) * 2
    sx, sy = axis(x, ZW, S), axis(y, ZH, S)
    x0, y0 = sx.to(tl.int32), sy.to(tl.int32)
    x1, y1 = tl.minimum(x0 + 1, ZW - 1), tl.minimum(y0 + 1, ZH - 1)
    wx = sx - x0
    # Le changement de cellule demi-pixel tombe sur une ligne paire. Les deux lignes
    # utilisent les mêmes voisins, et chaque écriture couvre des pixels contigus.
    wy = (sy - y0, axis(y + 1, ZH, S) - y0)
    idx = y * W + x
    for c in tl.static_range(5):
        a, b, d, e = head_samples(Head, c, y0, y1, x0, x1, ZH, ZW, PITCH, valid)
        upper = tl.fma(a, 1.0 - wx, b * wx)
        lower = tl.fma(d, 1.0 - wx, e * wx)
        for dy in tl.static_range(2):
            weight_y = wy[dy]
            value = decode(tl.fma(upper, 1.0 - weight_y, lower * weight_y), c, S)
            if c == 4:
                tl.store(Mask + idx + dy * W, value, valid)
            else:
                tl.store(Flow + c * H * W + idx + dy * W, value, valid)


@triton.jit
def warp_indices(x, y, fx, fy, H: tl.constexpr, W: tl.constexpr):
    sx = tl.clamp(x.to(tl.float32) + fx, 0.0, float(W - 1))
    sy = tl.clamp(y.to(tl.float32) + fy, 0.0, float(H - 1))
    x0, y0 = sx.to(tl.int32), sy.to(tl.int32)
    x1, y1 = tl.minimum(x0 + 1, W - 1), tl.minimum(y0 + 1, H - 1)
    return (y0 * W + x0, y0 * W + x1, y1 * W + x0, y1 * W + x1), sx - x0, sy - y0


@triton.jit
def warped(Image, indices, wx, wy, valid):
    i00, i01, i10, i11 = indices
    values = (
        tl.load(Image + i00, valid, 0.0).to(tl.float32),
        tl.load(Image + i01, valid, 0.0).to(tl.float32),
        tl.load(Image + i10, valid, 0.0).to(tl.float32),
        tl.load(Image + i11, valid, 0.0).to(tl.float32),
    )
    return half_round(bilinear(values, wx, wy))


@triton.jit
def blend_rgb(Pair01, Pair12, Out, x, y, values, H: tl.constexpr, W: tl.constexpr, valid):
    PLANE: tl.constexpr = H * W
    idx = y * W + x
    fx, fy, gx, gy, weight = values
    center, cx, cy = warp_indices(x, y, fx, fy, H, W)
    side, dx, dy = warp_indices(x, y, gx, gy, H, W)
    tau = 2.0 * tl.load(Pair01 + 6 * PLANE).to(tl.float32)
    earlier = tl.clamp((1.0 - tau) * 4096.0, 0.0, 1.0) >= 0.5
    Side = tl.where(earlier, Pair01, Pair12 + 3 * PLANE)
    complement = half_round(1.0 - weight)
    for c in tl.static_range(3):
        middle = warped(Pair01 + (3 + c) * PLANE, center, cx, cy, valid)
        other = warped(Side + c * PLANE, side, dx, dy, valid)
        result = half_round(middle * weight) + half_round(other * complement)
        tl.store(Out + c * PLANE + idx, result, valid)


@triton.jit
def finish_rgb(Head, Pair01, Pair12, Out, H: tl.constexpr, W: tl.constexpr, S: tl.constexpr, PITCH: tl.constexpr, BLOCK: tl.constexpr):
    tl.static_assert(H % (2 * S) == 0 and W % (2 * S) == 0)
    tl.static_assert(PITCH == 0 or PITCH >= 20)
    ZH: tl.constexpr = H // S
    ZW: tl.constexpr = W // S
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < H * W
    x, y = idx % W, idx // W
    sx, sy = axis(x, ZW, S), axis(y, ZH, S)
    x0, y0 = sx.to(tl.int32), sy.to(tl.int32)
    x1, y1 = tl.minimum(x0 + 1, ZW - 1), tl.minimum(y0 + 1, ZH - 1)
    values = ()
    for c in tl.static_range(5):
        samples = head_samples(Head, c, y0, y1, x0, x1, ZH, ZW, PITCH, valid)
        values += (decode(bilinear(samples, sx - x0, sy - y0), c, S),)
    blend_rgb(Pair01, Pair12, Out, x, y, values, H, W, valid)


@triton.jit
def finish_rgb_tile(
    Head, Pair01, Pair12, Out, H: tl.constexpr, W: tl.constexpr, S: tl.constexpr,
    PITCH: tl.constexpr, BLOCK: tl.constexpr,
):
    tl.static_assert(S == 4 or S == 8)
    tl.static_assert(H % (2 * S) == 0 and W % (2 * S) == 0)
    tl.static_assert(PITCH == 0 or PITCH >= 20)
    tl.static_assert(BLOCK % 32 == 0)
    ZH: tl.constexpr = H // S
    ZW: tl.constexpr = W // S
    lane = tl.arange(0, BLOCK).reshape((BLOCK // 32, 32))
    x = tl.program_id(0) * BLOCK + lane
    y = tl.full((BLOCK // 32, 32), tl.program_id(1), tl.int32)
    sx, sy = axis(x, ZW, S), axis(y, ZH, S)
    x0, y0 = sx.to(tl.int32), sy.to(tl.int32)
    x1, y1 = tl.minimum(x0 + 1, ZW - 1), tl.minimum(y0 + 1, ZH - 1)
    # Chaque groupe de 32 pixels de la ligne charge deux petits halos du Resize. Les quatre
    # lectures logiques se font dans les valeurs de ce groupe, avant les deux warps RGB.
    origin = (x // 32) * (32 // S) - 1
    source_x = tl.minimum(tl.maximum(origin + lane % 32, 0), ZW - 1)
    source_valid = lane % 32 < 32 // S + 2
    first = tl.minimum(tl.maximum(x0 - origin, 0), 32 // S + 1)
    second = tl.minimum(tl.maximum(x1 - origin, 0), 32 // S + 1)
    values = ()
    for c in tl.static_range(5):
        upper = head_value(Head, c, y0, source_x, ZH, ZW, PITCH, source_valid)
        lower = head_value(Head, c, y1, source_x, ZH, ZW, PITCH, source_valid)
        samples = (tl.gather(upper, first, 1), tl.gather(upper, second, 1),
                   tl.gather(lower, first, 1), tl.gather(lower, second, 1))
        values += (decode(bilinear(samples, sx - x0, sy - y0), c, S),)
    blend_rgb(Pair01, Pair12, Out, x, y, values, H, W, x < W)


@triton.jit
def finish_rgb_tile_pairs(
    Head, Pair01, Pair12, Out, H: tl.constexpr, W: tl.constexpr, S: tl.constexpr,
    PITCH: tl.constexpr, BLOCK: tl.constexpr,
):
    tl.static_assert(S == 4 or S == 8)
    tl.static_assert(H % (2 * S) == 0 and W % (2 * S) == 0)
    tl.static_assert(PITCH == 0 or PITCH >= 20)
    tl.static_assert(BLOCK % 32 == 0)
    ZH: tl.constexpr = H // S
    ZW: tl.constexpr = W // S
    lane = tl.arange(0, BLOCK).reshape((BLOCK // 32, 32))
    x = tl.program_id(0) * BLOCK + lane
    y = tl.full((BLOCK // 32, 32), 2 * tl.program_id(1), tl.int32)
    sx, sy = axis(x, ZW, S), axis(y, ZH, S)
    x0, y0 = sx.to(tl.int32), sy.to(tl.int32)
    x1, y1 = tl.minimum(x0 + 1, ZW - 1), tl.minimum(y0 + 1, ZH - 1)
    wx = sx - x0
    # Une paire qui commence sur une ligne paire reste dans la même cellule de Resize.
    wy_even, wy_odd = sy - y0, axis(y + 1, ZH, S) - y0
    origin = (x // 32) * (32 // S) - 1
    source_x = tl.minimum(tl.maximum(origin + lane % 32, 0), ZW - 1)
    source_valid = lane % 32 < 32 // S + 2
    first = tl.minimum(tl.maximum(x0 - origin, 0), 32 // S + 1)
    second = tl.minimum(tl.maximum(x1 - origin, 0), 32 // S + 1)
    even, odd = (), ()
    for c in tl.static_range(5):
        upper = head_value(Head, c, y0, source_x, ZH, ZW, PITCH, source_valid)
        lower = head_value(Head, c, y1, source_x, ZH, ZW, PITCH, source_valid)
        top = tl.fma(tl.gather(upper, first, 1), 1.0 - wx, tl.gather(upper, second, 1) * wx)
        bottom = tl.fma(tl.gather(lower, first, 1), 1.0 - wx, tl.gather(lower, second, 1) * wx)
        even += (decode(tl.fma(top, 1.0 - wy_even, bottom * wy_even), c, S),)
        odd += (decode(tl.fma(top, 1.0 - wy_odd, bottom * wy_odd), c, S),)
    blend_rgb(Pair01, Pair12, Out, x, y, even, H, W, x < W)
    blend_rgb(Pair01, Pair12, Out, x, y + 1, odd, H, W, x < W)
