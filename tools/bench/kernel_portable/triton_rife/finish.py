"""Fin de RIFE fusionné : dispersion des phases, flot, masque et mélange RVB."""
import triton
import triton.language as tl

# Évite que le compilateur remplace la somme des deux produits arrondis
# par une seule FMA FP16. Les FMA du warp sont écrites explicitement.
FINISH_OPTIONS = {"enable_fp_fusion": False}


@triton.jit
def _fp16(x):
    return x.to(tl.float16).to(tl.float32)


@triton.jit
def _tap(position, flow, low: tl.constexpr, high: tl.constexpr):
    at = tl.minimum(tl.maximum(position.to(tl.float32) + flow, low), high)
    index = at.to(tl.int32)
    return index, at - index.to(tl.float32)


@triton.jit
def _bilinear(plane, x, y, wx, wy, W: tl.constexpr, RIGHT: tl.constexpr, BOTTOM: tl.constexpr,
              valid):
    x1 = tl.minimum(x + 1, RIGHT - 1)
    y1 = tl.minimum(y + 1, BOTTOM - 1)
    a = tl.load(plane + y * W + x, valid, 0).to(tl.float32)
    b = tl.load(plane + y * W + x1, valid, 0).to(tl.float32)
    c = tl.load(plane + y1 * W + x, valid, 0).to(tl.float32)
    d = tl.load(plane + y1 * W + x1, valid, 0).to(tl.float32)
    row0 = tl.fma(a, 1.0 - wx, b * wx)
    row1 = tl.fma(c, 1.0 - wx, d * wx)
    return tl.fma(row0, 1.0 - wy, row1 * wy)


@triton.jit
def _cubic_weight(t, i: tl.constexpr):
    square = t * t
    cube = square * t
    if i == 0:
        return -0.5 * cube + square - 0.5 * t
    elif i == 1:
        return 1.5 * cube - 2.5 * square + 1.0
    elif i == 2:
        return -1.5 * cube + 2.0 * square + 0.5 * t
    else:
        return 0.5 * cube - 0.5 * square


@triton.jit
def _cubic(plane, x, y, wx, wy, W: tl.constexpr, LEFT: tl.constexpr, TOP: tl.constexpr,
           RIGHT: tl.constexpr, BOTTOM: tl.constexpr, valid):
    acc = tl.full(x.shape, 0, tl.float32)
    low = tl.full(x.shape, float("inf"), tl.float32)
    high = tl.full(x.shape, -float("inf"), tl.float32)
    for j in tl.static_range(4):
        row = tl.minimum(tl.maximum(y - 1 + j, TOP), BOTTOM - 1)
        horizontal = tl.full(x.shape, 0, tl.float32)
        for i in tl.static_range(4):
            col = tl.minimum(tl.maximum(x - 1 + i, LEFT), RIGHT - 1)
            value = tl.load(plane + row * W + col, valid, 0).to(tl.float32)
            horizontal = tl.fma(value, _cubic_weight(wx, i), horizontal)
            if (i == 1 or i == 2) and (j == 1 or j == 2):
                low = tl.minimum(low, value)
                high = tl.maximum(high, value)
        acc = tl.fma(horizontal, _cubic_weight(wy, j), acc)
    return tl.minimum(tl.maximum(acc, low), high)


@triton.jit
def _delta(Head, cell, phase, valid, C: tl.constexpr, Y_PLANE: tl.constexpr, Y_PITCH: tl.constexpr):
    # DepthToSpace, mode CRD, sur les cinq canaux utiles de la dernière tête.
    if Y_PITCH:
        offset = cell * Y_PITCH + 4 * C + phase
    else:
        offset = (4 * C + phase) * Y_PLANE + cell
    return tl.load(Head + offset, valid, 0).to(tl.float32)


@triton.jit
def _flow(Previous, Head, pixel, cell, phase, valid, C: tl.constexpr, PLANE: tl.constexpr,
          Y_PLANE: tl.constexpr, X_PITCH: tl.constexpr, Y_PITCH: tl.constexpr):
    if X_PITCH == 4:
        offset = 4 * pixel + C
    elif X_PITCH:
        offset = pixel * X_PITCH + 24 + C
    else:
        offset = (24 + C) * PLANE + pixel
    prev = tl.load(Previous + offset, valid, 0).to(tl.float32)
    return _fp16(prev + _delta(Head, cell, phase, valid, C, Y_PLANE, Y_PITCH))


@triton.jit
def finish(Frames, Previous, Head, Output, Flow, Mask, H: tl.constexpr, W: tl.constexpr,
           Y_H: tl.constexpr, Y_W: tl.constexpr, X_PITCH: tl.constexpr, Y_PITCH: tl.constexpr,
           LEFT: tl.constexpr, TOP: tl.constexpr, RIGHT: tl.constexpr, BOTTOM: tl.constexpr,
           MOTION: tl.constexpr, CUBIC: tl.constexpr, TILE: tl.constexpr, TILE_WIDTH: tl.constexpr):
    PLANE: tl.constexpr = H * W
    Y_PLANE: tl.constexpr = Y_H * Y_W
    lane = tl.arange(0, TILE)
    if TILE_WIDTH:
        x = tl.program_id(0) * TILE_WIDTH + lane % TILE_WIDTH
        y = tl.program_id(1) * (TILE // TILE_WIDTH) + lane // TILE_WIDTH
        valid = (x < W) & (y < H)
        pixel = y * W + x
    else:
        pixel = tl.program_id(0) * TILE + lane
        valid = pixel < PLANE
        x = pixel % W
        y = pixel // W
    cell = (y // 2) * Y_W + x // 2
    phase = 2 * (y % 2) + x % 2
    a_x = _flow(Previous, Head, pixel, cell, phase, valid, 0, PLANE, Y_PLANE, X_PITCH, Y_PITCH)
    a_y = _flow(Previous, Head, pixel, cell, phase, valid, 1, PLANE, Y_PLANE, X_PITCH, Y_PITCH)
    b_x = _flow(Previous, Head, pixel, cell, phase, valid, 2, PLANE, Y_PLANE, X_PITCH, Y_PITCH)
    b_y = _flow(Previous, Head, pixel, cell, phase, valid, 3, PLANE, Y_PLANE, X_PITCH, Y_PITCH)
    logit = _delta(Head, cell, phase, valid, 4, Y_PLANE, Y_PITCH)
    mask = _fp16(tl.div_rn(1.0, 1.0 + tl.exp(-logit)))
    if MOTION:
        tl.store(Flow + pixel, a_x, valid)
        tl.store(Flow + PLANE + pixel, a_y, valid)
        tl.store(Flow + 2 * PLANE + pixel, b_x, valid)
        tl.store(Flow + 3 * PLANE + pixel, b_y, valid)
        tl.store(Mask + pixel, mask, valid)
    else:
        ax, awx = _tap(x, a_x, LEFT, RIGHT - 1)
        ay, awy = _tap(y, a_y, TOP, BOTTOM - 1)
        bx, bwx = _tap(x, b_x, LEFT, RIGHT - 1)
        by, bwy = _tap(y, b_y, TOP, BOTTOM - 1)
        rest = _fp16(1.0 - mask)
        for ch in tl.static_range(3):
            a = Frames + ch * PLANE
            b = Frames + (ch + 3) * PLANE
            if CUBIC:
                warp_a = _cubic(a, ax, ay, awx, awy, W, LEFT, TOP, RIGHT, BOTTOM, valid)
                warp_b = _cubic(b, bx, by, bwx, bwy, W, LEFT, TOP, RIGHT, BOTTOM, valid)
            else:
                warp_a = _bilinear(a, ax, ay, awx, awy, W, RIGHT, BOTTOM, valid)
                warp_b = _bilinear(b, bx, by, bwx, bwy, W, RIGHT, BOTTOM, valid)
            blended = _fp16(_fp16(warp_a) * mask) + _fp16(_fp16(warp_b) * rest)
            tl.store(Output + ch * PLANE + pixel, blended, valid)
