"""Stencil HWC C64, filtre KRSC et biais FP32. Une tuile traite BM pixels et tous les canaux."""
import triton
import triton.language as tl


@triton.jit
def convolution(X, W, B, Y, WIDTH: tl.constexpr, HEIGHT: tl.constexpr, BM: tl.constexpr, STAGES: tl.constexpr):
    p = tl.program_id(0) * BM + tl.arange(0, BM)
    ky = p // WIDTH
    kx = p % WIDTH
    n = tl.arange(0, 64)
    k = tl.arange(0, 64)
    acc = tl.full((BM, 64), 0, tl.float16)
    for tap in tl.range(0, 9, num_stages=STAGES):
        y = ky + tap // 3 - 1
        x = kx + tap % 3 - 1
        valid = (y >= 0) & (y < HEIGHT) & (x >= 0) & (x < WIDTH)
        a = tl.load(X + (y * WIDTH + x)[:, None] * 64 + k[None, :], valid[:, None], 0.)
        b = tl.load(W + k[:, None] + tap * 64 + n[None, :] * 576)
        acc = tl.dot(a, b, acc, out_dtype=tl.float16)
    value = acc.to(tl.float32)
    value = tl.where(value == value, tl.clamp(value, -65504., 65504.), 0.)
    value = tl.clamp(value + tl.load(B + n)[None, :], 0., 65504.)
    tl.store(Y + p[:, None] * 64 + n[None, :], value.to(tl.float16), (p < HEIGHT * WIDTH)[:, None])
