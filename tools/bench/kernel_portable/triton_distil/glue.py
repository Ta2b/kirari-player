"""Entrée du bloc suivant à partir du flot et des attributs du bloc précédent."""

import triton
import triton.language as tl

from finish import axis, bilinear, half_round, head_samples, warp_indices, warped


@triton.jit
def resize_head(Head, c: tl.constexpr, sx, sy, H: tl.constexpr, W: tl.constexpr, valid):
    x0, y0 = sx.to(tl.int32), sy.to(tl.int32)
    x1, y1 = tl.minimum(x0 + 1, W - 1), tl.minimum(y0 + 1, H - 1)
    samples = head_samples(Head, c, y0, y1, x0, x1, H, W, 0, valid)
    return half_round(bilinear(samples, sx - x0, sy - y0))


@triton.jit
def drba_glue(Head, X, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    tl.static_assert(H % 4 == 0 and W % 4 == 0)
    PLANE: tl.constexpr = H * W
    ZH: tl.constexpr = H // 2
    ZW: tl.constexpr = W // 2
    group = tl.program_id(1)
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pixel < PLANE
    x, y = pixel % W, pixel // W
    sx, sy = axis(x, ZW, 2), axis(y, ZH, 2)
    if group == 0:
        for c in tl.static_range(4):
            flow = 2.0 * resize_head(Head, c, sx, sy, ZH, ZW, valid)
            tl.store(X + (105 + c) * PLANE + pixel, flow, valid)
        for c in tl.static_range(4, 13):
            value = resize_head(Head, c, sx, sy, ZH, ZW, valid)
            tl.store(X + (92 + c) * PLANE + pixel, value, valid)
    else:
        if group == 1:
            fx = 2.0 * resize_head(Head, 0, sx, sy, ZH, ZW, valid)
            fy = 2.0 * resize_head(Head, 1, sx, sy, ZH, ZW, valid)
        else:
            fx = 2.0 * resize_head(Head, 2, sx, sy, ZH, ZW, valid)
            fy = 2.0 * resize_head(Head, 3, sx, sy, ZH, ZW, valid)
        warp, wx, wy = warp_indices(x, y, half_round(fx), half_round(fy), H, W)
        # Les plans 0–56 et le temps sont déjà présents. Chaque groupe lit ces plans
        # fixes et écrit uniquement ses propres plans, sans dépendre des autres groupes.
        tau = tl.load(X + 95 * PLANE).to(tl.float32)
        before = tl.clamp((1.0 - tau) * 4096.0, 0.0, 1.0) >= 0.5
        image = tl.where(group == 1, 3, tl.where(before, 0, 6))
        encoding = tl.where(group == 1, 25, tl.where(before, 9, 41))
        for c in tl.static_range(3):
            value = warped(X + (image + c) * PLANE, warp, wx, wy, valid)
            tl.store(X + (57 + 3 * (group - 1) + c) * PLANE + pixel, value, valid)
        for c in tl.range(16, loop_unroll_factor=4):
            value = warped(X + (encoding + c) * PLANE, warp, wx, wy, valid)
            tl.store(X + (63 + 16 * (group - 1) + c) * PLANE + pixel, value, valid)
