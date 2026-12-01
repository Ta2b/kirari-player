"""Winograd FP16 F(2,3) vertical. Les trois positions horizontales restent directes."""
import numpy as np
import triton
import triton.language as tl


def transform_weights(raw):
    """Prépare U[dx, point, K, N] à partir du filtre KRSC, hors inférence."""
    w0, w1, w2 = np.moveaxis(raw.reshape(64, 3, 3, 64).astype(np.float32), 1, 0)
    weights = np.stack((w0, (w0 + w1 + w2) * 0.5, (w0 - w1 + w2) * 0.5, w2), axis=1)
    return np.ascontiguousarray(weights.transpose(2, 1, 3, 0), dtype=np.float16)


@triton.jit
def read(X, x, y, k, W: tl.constexpr, H: tl.constexpr, active=True):
    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H) & active
    return tl.load(X + (y * W + x)[:, None] * 64 + k[None, :], valid[:, None], 0.)


@triton.jit
def store(Y, x, y, n, value, bias, W: tl.constexpr, H: tl.constexpr, RELU: tl.constexpr = True):
    # Le CUDA natif arrondit la transformée inverse avant le biais du noyau ReLU.
    rounded = tl.clamp(value, -65504., 65504.).to(tl.float16).to(tl.float32)
    low: tl.constexpr = 0. if RELU else -65504.
    result = tl.clamp(rounded + bias[None, :], low, 65504.).to(tl.float16)
    tl.store(Y + (y * W + x)[:, None] * 64 + n[None, :], result,
             ((x < W) & (y < H))[:, None])


@triton.jit
def vertical(X, U, B, Y, W: tl.constexpr, H: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
             STAGES: tl.constexpr, HORIZONTAL: tl.constexpr, FP32: tl.constexpr, ROW: tl.constexpr, BK: tl.constexpr, NK: tl.constexpr,
             RELU: tl.constexpr = True, FLAT_TILES: tl.constexpr = False):
    p = tl.program_id(0) * BM + tl.arange(0, BM)
    if FLAT_TILES:
        tl.static_assert(BN == 64)
        tiles: tl.constexpr = triton.cdiv(W, BM)
        x = (tl.program_id(0) % tiles) * BM + tl.arange(0, BM)
        y = tl.full((BM,), 2 * (tl.program_id(0) // tiles), tl.int32)
    elif ROW:
        x = p
        y = tl.full((BM,), 2 * tl.program_id(2), tl.int32)
    else:
        x, y = p % W, 2 * (p // W)
    channels = tl.arange(0, BK)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc_type: tl.constexpr = tl.float32 if FP32 else tl.float16
    a = tl.full((BM, BN), 0., acc_type)
    b = tl.full((BM, BN), 0., acc_type)
    c = tl.full((BM, BN), 0., acc_type)
    d = tl.full((BM, BN), 0., acc_type)
    for i in tl.range(0, 3 * (64 // BK), num_stages=STAGES, loop_unroll_factor=HORIZONTAL):
        tap = i // (64 // BK)
        k = (i % (64 // BK)) * BK + channels
        dx = x + tap - 1
        d0 = read(X, dx, y - 1, k, W, H)
        d1 = read(X, dx, y, k, W, H)
        d2 = read(X, dx, y + 1, k, W, H)
        d3 = read(X, dx, y + 2, k, W, H)
        if NK:
            offsets = k[:, None] + n[None, :] * 64
        else:
            offsets = k[:, None] * 64 + n[None, :]
        u = U + tap * 4 * 4096 + offsets
        a = tl.dot((d0-d2).to(tl.float16), tl.load(u), a, out_dtype=acc_type)
        b = tl.dot((d1+d2).to(tl.float16), tl.load(u + 4096), b, out_dtype=acc_type)
        c = tl.dot((d2-d1).to(tl.float16), tl.load(u + 8192), c, out_dtype=acc_type)
        d = tl.dot((d1-d3).to(tl.float16), tl.load(u + 12288), d, out_dtype=acc_type)
    bias = tl.load(B + n)
    store(Y, x, y, n, a.to(tl.float32) + b.to(tl.float32) + c.to(tl.float32), bias, W, H, RELU)
    store(Y, x, y + 1, n, b.to(tl.float32) - c.to(tl.float32) - d.to(tl.float32), bias, W, H, RELU)


@triton.jit
def reuse_halo(X, U, B, Y, W: tl.constexpr, H: tl.constexpr, BM: tl.constexpr, STAGES: tl.constexpr):
    x0 = tl.program_id(0) * BM
    row = 2 * tl.program_id(1)
    p = tl.arange(0, BM)
    q = tl.arange(0, BM * 2)
    k = tl.arange(0, 64)
    x = x0 + q - 1
    y = tl.full((2 * BM,), row, tl.int32)
    # Un seul chargement masqué du halo. Deux lignes de sortie utilisent les
    # quatre lignes transformées, elles-mêmes relues aux trois offsets x.
    d0 = read(X, x, y - 1, k, W, H, q < BM + 2)
    d1 = read(X, x, y, k, W, H, q < BM + 2)
    d2 = read(X, x, y + 1, k, W, H, q < BM + 2)
    d3 = read(X, x, y + 2, k, W, H, q < BM + 2)
    v0 = (d0 - d2).to(tl.float16)
    v1 = (d1 + d2).to(tl.float16)
    v2 = (d2 - d1).to(tl.float16)
    v3 = (d1 - d3).to(tl.float16)
    a = tl.full((BM, 64), 0., tl.float16)
    b = tl.full((BM, 64), 0., tl.float16)
    c = tl.full((BM, 64), 0., tl.float16)
    d = tl.full((BM, 64), 0., tl.float16)
    for tap in tl.range(0, 3, num_stages=STAGES):
        indices = tl.broadcast_to((p + tap)[:, None], (BM, 64))
        weights = U + tap * 4 * 4096 + k[:, None] * 64 + k[None, :]
        a = tl.dot(tl.gather(v0, indices, 0), tl.load(weights), a, out_dtype=tl.float16)
        b = tl.dot(tl.gather(v1, indices, 0), tl.load(weights + 4096), b, out_dtype=tl.float16)
        c = tl.dot(tl.gather(v2, indices, 0), tl.load(weights + 8192), c, out_dtype=tl.float16)
        d = tl.dot(tl.gather(v3, indices, 0), tl.load(weights + 12288), d, out_dtype=tl.float16)
    y0 = tl.full((BM,), row, tl.int32)
    bias = tl.load(B + k)
    store(Y, x0 + p, y0, k, a.to(tl.float32) + b.to(tl.float32) + c.to(tl.float32), bias, W, H)
    store(Y, x0 + p, y0 + 1, k, b.to(tl.float32) - c.to(tl.float32) - d.to(tl.float32), bias, W, H)
