"""Essai D1 C32 : F(2,3) vertical, prises horizontales directes K64+K32."""

import triton
import triton.language as tl


@triton.jit
def _read(X, x, y, k, H: tl.constexpr, W: tl.constexpr):
    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    return tl.load(X + (y * W + x) * 32 + k, valid, 0.).to(tl.float32)


@triton.jit
def _accumulate(X, U, x, y, n, a, b, c, d, H: tl.constexpr, W: tl.constexpr,
                TAP: tl.constexpr, K: tl.constexpr):
    # Chaque phase possède ses trois prises horizontales contiguës. Deux
    # prises couvrent K64, la troisième K32, sans MMA sur 32 canaux de padding.
    kk = tl.arange(0, K)
    px = x[:, None] + TAP + kk[None, :] // 32 - 1
    ck = kk[None, :] % 32
    yp = y[:, None]
    v0 = _read(X, px, yp - 1, ck, H, W)
    v1 = _read(X, px, yp, ck, H, W)
    v2 = _read(X, px, yp + 1, ck, H, W)
    v3 = _read(X, px, yp + 2, ck, H, W)
    off = (TAP * 32 + kk[:, None]) * 32 + n[None, :]
    stride: tl.constexpr = 3 * 32 * 32
    a = tl.dot((v0 - v2).to(tl.float16), tl.load(U + off), a, out_dtype=tl.float32)
    b = tl.dot((v1 + v2).to(tl.float16), tl.load(U + stride + off), b, out_dtype=tl.float32)
    c = tl.dot((v2 - v1).to(tl.float16), tl.load(U + 2 * stride + off), c, out_dtype=tl.float32)
    d = tl.dot((v1 - v3).to(tl.float16), tl.load(U + 3 * stride + off), d, out_dtype=tl.float32)
    return a, b, c, d


@triton.jit
def _store(X, Y, x, y, n, value, bias, slope, H: tl.constexpr, W: tl.constexpr):
    # Le lecteur arrondit la convolution+biais avant le skip puis la pente.
    addr = (y * W + x)[:, None] * 32 + n[None, :]
    valid = ((y < H) & (x < W))[:, None]
    skip = tl.load(X + addr, valid, 0.).to(tl.float32)
    conv = tl.clamp(value + bias[None, :], -65504., 65504.).to(tl.float16)
    total = conv.to(tl.float32) + skip
    active = tl.where(total < 0., total * slope[None, :], total)
    tl.store(Y + addr, tl.clamp(active, -65504., 65504.).to(tl.float16), valid)


@triton.jit
def residual_vertical(X, U, Bias, Slope, Y, H: tl.constexpr, W: tl.constexpr,
                      BM: tl.constexpr, PACKED: tl.constexpr):
    """HWC32 FP16 in/out, U[phase, prise x, K, N] FP16, sommes FP32."""
    x = tl.program_id(0) * BM + tl.arange(0, BM)
    y = tl.full((BM,), 2 * tl.program_id(1), tl.int32)
    n = tl.arange(0, 32)
    a = tl.full((BM, 32), 0., tl.float32)
    b = tl.full((BM, 32), 0., tl.float32)
    c = tl.full((BM, 32), 0., tl.float32)
    d = tl.full((BM, 32), 0., tl.float32)
    if PACKED:
        a, b, c, d = _accumulate(X, U, x, y, n, a, b, c, d, H, W, 0, 64)
        a, b, c, d = _accumulate(X, U, x, y, n, a, b, c, d, H, W, 2, 32)
    else:
        for tap in tl.static_range(3):
            a, b, c, d = _accumulate(X, U, x, y, n, a, b, c, d, H, W, tap, 32)
    bias = tl.load(Bias + n)
    slope = tl.load(Slope + n)
    _store(X, Y, x, y, n, a + b + c, bias, slope, H, W)
    _store(X, Y, x, y + 1, n, b - c - d, bias, slope, H, W)
