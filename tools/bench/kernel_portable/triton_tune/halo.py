"""Réutilise chaque bande de pixels pour les trois positions horizontales du filtre."""
import triton
import triton.language as tl


@triton.jit
def halo(X, W, B, Y, WIDTH: tl.constexpr, HEIGHT: tl.constexpr,
         BM: tl.constexpr, STAGES: tl.constexpr):
    start = tl.program_id(0) * BM
    col = start % WIDTH
    row = start // WIDTH
    i = tl.arange(0, BM)
    c = tl.arange(0, 64)
    x = col + i
    acc = tl.full((BM, 64), 0, tl.float16)
    for r in tl.range(0, 3, num_stages=STAGES):
        y = row + r - 1
        row_ok = (y >= 0) & (y < HEIGHT)
        base = X + (y * WIDTH + x[:, None]) * 64 + c[None, :]
        middle = tl.load(base, (row_ok & (x < WIDTH))[:, None], 0.)
        for d in tl.static_range(-1, 2):
            if d == 0:
                a = middle
            else:
                perm = tl.broadcast_to(((i + d) % BM)[:, None], (BM, 64))
                rotated = tl.gather(middle, perm, 0)
                outside = (i + d < 0) | (i + d >= BM)
                edge = tl.load(base + d * 64,
                               (outside & row_ok & (x + d >= 0) & (x + d < WIDTH))[:, None], 0.)
                a = tl.where(outside[:, None], edge, rotated)
            b = tl.load(W + ((r * 3 + d + 1) * 64 + c[:, None]) * 64 + c[None, :])
            acc = tl.dot(a, b, acc, out_dtype=tl.float16)
    v = acc.to(tl.float32)
    v = tl.where(v == v, tl.clamp(v, -65504., 65504.), 0.)
    v = tl.clamp(v + tl.load(B + c)[None, :], 0., 65504.)
    tl.store(Y + (start + i[:, None]) * 64 + c[None, :], v.to(tl.float16))
