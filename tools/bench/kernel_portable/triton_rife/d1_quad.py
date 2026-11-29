"""Recalage D1 par groupes 2×2, avec prises de l'agrandissement partagées."""
import triton
import triton.language as tl

from d1 import _warped
from d2 import _quad


@triton.jit
def prepare_d1_stripe_quad(Frames, FeaturesA, FeaturesB, Y3, Flow, Row, Output,
                           H: tl.constexpr, W: tl.constexpr, TILE: tl.constexpr, ROWS: tl.constexpr):
    tl.static_assert(ROWS % 2 == 0 and H % 4 == 0 and W % 4 == 0)
    PAIRS_X: tl.constexpr = W // 2 + 1
    PAIRS_Y: tl.constexpr = ROWS // 2 + 1
    RAW: tl.constexpr = 4 * TILE
    top = tl.load(Row).to(tl.int32) - 1

    # Les positions 2k+1 et 2k+2 ont les mêmes coins à l'échelle 2.
    # Les groupes de bord commencent en −1 ou débordent d'un côté.
    i = tl.arange(0, RAW)
    quad = tl.program_id(0) * TILE + i // 4
    x = 2 * (quad % PAIRS_X) - 1 + i % 2
    row = 2 * (quad // PAIRS_X) + i % 4 // 2
    y = top + row
    valid = (row <= ROWS) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    pixel = y * W + x
    c = tl.arange(0, 4)[None, :]
    flow = tl.load(Flow + pixel[:, None] * 4 + c, valid[:, None], 0)
    colors = _warped(Frames, FeaturesA, FeaturesB, Y3, x, y, flow.to(tl.float32), valid,
                     H, W, RAW, 2, True, False)
    dest = Output + (row * W + x)[:, None] * 28
    channel = tl.arange(0, 16)[None, :]
    tl.store(dest + channel, colors, valid[:, None] & (channel < 15))
    tl.store(dest + 24 + c, flow, valid[:, None])

    p = tl.program_id(0) * TILE + tl.arange(0, TILE)
    qx = (2 * (p % PAIRS_X) - 1)[:, None]
    qy = (top + 2 * (p // PAIRS_X))[:, None]
    inside = (p < PAIRS_X * PAIRS_Y)[:, None] & (qy < H) & (qy + 1 >= 0)
    mask = _quad(Y3, qx, qy, 4, inside, H, W, 2, TILE, 1)
    attr = tl.arange(0, 8)[None, :]
    previous = _quad(Y3, qx, qy, attr + 5, inside, H, W, 2, TILE, 8)
    tl.store(dest + 15, mask, valid[:, None])
    tl.store(dest + 16 + attr, previous, valid[:, None])
