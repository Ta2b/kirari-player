"""Convolution directe avec poids prérangés et traitement distinct des tuiles de bord."""
import triton
import triton.language as tl


@triton.jit
def taps(X, W, ky, kx, WIDTH: tl.constexpr, HEIGHT: tl.constexpr,
         BM: tl.constexpr, STAGES: tl.constexpr, PACKED: tl.constexpr,
         EDGE: tl.constexpr, UNROLL: tl.constexpr, CACHE: tl.constexpr):
    n = tl.arange(0, 64)
    k = tl.arange(0, 64)
    acc = tl.full((BM, 64), 0, tl.float16)
    for tap in tl.range(0, 9, num_stages=STAGES, loop_unroll_factor=UNROLL):
        y = ky + tap // 3 - 1
        x = kx + tap % 3 - 1
        y = y + tl.full((BM,), 0, tl.int32)
        ptr = X + (y * WIDTH + x)[:, None] * 64 + k[None, :]
        if EDGE:
            v = tl.load(ptr, ((y >= 0) & (y < HEIGHT) & (x >= 0) & (x < WIDTH))[:, None], 0., cache_modifier=CACHE)
        else:
            v = tl.load(ptr, cache_modifier=CACHE)
        if PACKED == 2:
            b = tl.load(W + (tap * 64 + n[None, :]) * 64 + k[:, None])
        elif PACKED:
            b = tl.load(W + (tap * 64 + k[:, None]) * 64 + n[None, :])
        else:
            b = tl.load(W + k[:, None] + tap * 64 + n[None, :] * 576)
        acc = tl.dot(v, b, acc, out_dtype=tl.float16)
    return acc


@triton.jit
def direct(X, W, B, Y, WIDTH: tl.constexpr, HEIGHT: tl.constexpr, BM: tl.constexpr,
           STAGES: tl.constexpr, PACKED: tl.constexpr, SPLIT: tl.constexpr,
           UNROLL: tl.constexpr, CACHE: tl.constexpr = ""):
    start = tl.program_id(0) * BM
    p = start + tl.arange(0, BM)
    if SPLIT:
        tl.static_assert(WIDTH % BM == 0)
        row, col = start // WIDTH, start % WIDTH
        if (row > 0) & (row < HEIGHT - 1) & (col > 0) & (col + BM < WIDTH):
            acc = taps(X, W, row, col + tl.arange(0, BM), WIDTH, HEIGHT, BM, STAGES, PACKED, False, UNROLL, CACHE)
        else:
            acc = taps(X, W, tl.full((BM,), 0, tl.int32) + row,
                       col + tl.arange(0, BM), WIDTH, HEIGHT, BM, STAGES, PACKED, True, UNROLL, CACHE)
    else:
        acc = taps(X, W, p // WIDTH, p % WIDTH, WIDTH, HEIGHT, BM, STAGES, PACKED, True, UNROLL, CACHE)
    n = tl.arange(0, 64)
    value = acc.to(tl.float32)
    value = tl.where(value == value, tl.clamp(value, -65504., 65504.), 0.)
    value = tl.clamp(value + tl.load(B + n)[None, :], 0., 65504.)
    tl.store(Y + p[:, None] * 64 + n[None, :], value.to(tl.float16), (p < HEIGHT * WIDTH)[:, None])
