"""Tête TemporalFix : activations persistantes par CTA, aucun intermédiaire global."""

import triton
import triton.language as tl


@triton.jit
def _part(X, Weights, x, y, n, support, acc, valid,
          H: tl.constexpr, W: tl.constexpr, BM: tl.constexpr, PART: tl.constexpr):
    if PART == 0:
        C: tl.constexpr = 25
        ITER: tl.constexpr = 4
    elif PART == 1:
        C: tl.constexpr = 7
        ITER: tl.constexpr = 1
    else:
        C: tl.constexpr = 18
        ITER: tl.constexpr = 3
    for group in tl.static_range(ITER):
        k = group * 64 + tl.arange(0, 64)
        cc = k % C
        if PART == 1:
            c = tl.where(cc < 3, cc, cc + 6)
        elif PART == 2:
            c = tl.where(cc < 6, cc + 3, cc + 7)
        else:
            c = cc
        tap = k // C
        xx = x[:, None] + tap[None, :] % 3 - 1
        yy = y[:, None] + tap[None, :] // 3 - 1
        mask = valid[:, None] & (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H) & (k[None, :] < 9 * C)
        a = tl.load(X + ((support * H + yy) * W + xx) * 32 + c[None, :], mask, 0.)
        b = tl.load(Weights + k[:, None] * 32 + n[None, :])
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    return acc


@triton.jit
def _activate(acc, bias, ok, alpha: tl.constexpr):
    # Même frontière d'arrondi que la tête CUDA native.
    z = (acc + bias[None, :]).to(tl.float16).to(tl.float32)
    return tl.where(ok[:, None], tl.where(z < 0., z * alpha, z), 0.).to(tl.float16)


@triton.jit
def _halo(activation, m, channels, TAP: tl.constexpr, SRC_W: tl.constexpr,
          DST_W: tl.constexpr, SRC_M: tl.constexpr, DST_M: tl.constexpr):
    # Pour les lignes de padding M, les indices restent néanmoins dans la source.
    i = ((m // DST_W + TAP // 3) * SRC_W + m % DST_W + TAP % 3) % SRC_M
    return tl.gather(activation, tl.broadcast_to(i[:, None], (DST_M, 32)), 0)


@triton.jit
def _rest(a1, W2, W3, B2, B3, Y, n, tile_x, tile_y, support,
          H: tl.constexpr, W: tl.constexpr, TX: tl.constexpr, TY: tl.constexpr,
          M1: tl.constexpr, M2: tl.constexpr, MO: tl.constexpr, alpha: tl.constexpr):
    m2 = tl.arange(0, M2)
    m2x = tile_x + m2 % (TX + 2) - 1
    m2y = tile_y + m2 // (TX + 2) - 1
    ok2 = (m2 < (TX + 2) * (TY + 2)) & (m2x >= 0) & (m2x < W) & (m2y >= 0) & (m2y < H)
    acc2 = tl.full((M2, 32), 0., tl.float32)
    for tap in tl.static_range(9):
        input2 = _halo(a1, m2, n, tap, TX + 4, TX + 2, M1, M2)
        w2 = tl.load(W2 + (tap * 32 + n[:, None]) * 32 + n[None, :])
        acc2 = tl.dot(input2, w2, acc2, out_dtype=tl.float32)
    a2 = _activate(acc2, tl.load(B2 + n), ok2, alpha)
    mo = tl.arange(0, MO)
    ox = tile_x + mo % TX
    oy = tile_y + mo // TX
    total = tl.full((MO, 32), 0., tl.float32)
    for tap in tl.static_range(9):
        input3 = _halo(a2, mo, n, tap, TX + 2, TX, M2, MO).to(tl.float32)
        w3 = tl.load(W3 + tap * 32 + n)
        total = tl.fma(input3, w3[None, :], total)
    result = tl.sum(total, 1) + tl.load(B3)
    valid = (mo < TX * TY) & (ox < W) & (oy < H)
    # Toutes les composantes du pas HWC8 sont définies.
    c = tl.arange(0, 8)
    tl.store(Y + (((support * H + oy) * W + ox) * 8)[:, None] + c[None, :],
             tl.where(c[None, :] == 0, result[:, None], 0.), valid[:, None])


@triton.jit
def fused_head(X, Full, Shared, Other, W2, W3, B1, B2, B3, Y,
               H: tl.constexpr, W: tl.constexpr, TX: tl.constexpr, TY: tl.constexpr,
               M1: tl.constexpr, M2: tl.constexpr, MO: tl.constexpr,
               SHARE: tl.constexpr, ALPHA: tl.constexpr):
    tile_x = tl.program_id(0) * TX
    tile_y = tl.program_id(1) * TY
    m1 = tl.arange(0, M1)
    n = tl.arange(0, 32)
    x = tile_x + m1 % (TX + 4) - 2
    y = tile_y + m1 // (TX + 4) - 2
    valid = m1 < (TX + 4) * (TY + 4)
    ok = valid & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    acc0 = tl.full((M1, 32), 0., tl.float32)
    bias = tl.load(B1 + n)
    if SHARE:
        common = _part(X, Shared, x, y, n, 0, acc0, valid, H, W, M1, 1)
        # La contribution FP32 du centre reste dans cette tuile pendant les six appuis.
        # Aucun échange entre CTA, donc aucun cache global de contributions.
        for support in tl.range(0, 6, loop_unroll_factor=1):
            acc1 = _part(X, Other, x, y, n, support, common, valid, H, W, M1, 2)
            a1 = _activate(acc1, bias, ok, ALPHA)
            _rest(a1, W2, W3, B2, B3, Y, n, tile_x, tile_y, support,
                  H, W, TX, TY, M1, M2, MO, ALPHA)
    else:
        support = tl.program_id(2)
        acc1 = _part(X, Full, x, y, n, support, acc0, valid, H, W, M1, 0)
        a1 = _activate(acc1, bias, ok, ALPHA)
        _rest(a1, W2, W3, B2, B3, Y, n, tile_x, tile_y, support,
              H, W, TX, TY, M1, M2, MO, ALPHA)
