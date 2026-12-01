"""Réductions d'images, d'encodages et préparation du temps dans X0, X1 et X2."""

import triton
import triton.language as tl


@triton.jit
def reduce_plane(Plane, pixel, XW: tl.constexpr, YW: tl.constexpr, SCALE: tl.constexpr, valid):
    y, x = pixel // YW, pixel % YW
    i00 = (SCALE * y + SCALE // 2 - 1) * XW + SCALE * x + SCALE // 2 - 1
    a = tl.load(Plane + i00, valid, 0.0).to(tl.float32)
    b = tl.load(Plane + i00 + 1, valid, 0.0).to(tl.float32)
    c = tl.load(Plane + i00 + XW, valid, 0.0).to(tl.float32)
    d = tl.load(Plane + i00 + XW + 1, valid, 0.0).to(tl.float32)
    return ((a + b) + c + d) * 0.25


@triton.jit
def drba_prepare_images(Pair01, Pair12, Out, H: tl.constexpr, W: tl.constexpr,
                        SCALE: tl.constexpr, TIME_CHANNEL: tl.constexpr, BLOCK: tl.constexpr):
    tl.static_assert(SCALE >= 2 and SCALE % 2 == 0 and H % SCALE == 0 and W % SCALE == 0)
    OW: tl.constexpr = W // SCALE
    COUNT: tl.constexpr = H * W // (SCALE * SCALE)
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pixel < COUNT
    c = tl.program_id(1)
    if c == 9 and TIME_CHANNEL >= 0:
        tau = tl.load(Pair01 + 6 * H * W).to(tl.float32) * 2.0
        tl.store(Out + TIME_CHANNEL * COUNT + pixel, tau, valid)
    else:
        # Image 0 et image 1 dans pair01. Image 2 dans les plans 3–5 de pair12.
        plane = tl.where(c < 6, Pair01 + c * H * W, Pair12 + (c - 3) * H * W)
        value = reduce_plane(plane, pixel, W, OW, SCALE, valid)
        tl.store(Out + c * COUNT + pixel, value, valid)


@triton.jit
def drba_refresh_time(Pair01, X0, X1, X2, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    S0: tl.constexpr = H * W // 256
    S1: tl.constexpr = H * W // 64
    S2: tl.constexpr = H * W // 16
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tau = tl.load(Pair01 + 6 * H * W).to(tl.float32) * 2.0
    tl.store(X0 + 57 * S0 + pixel, tau, pixel < S0)
    tl.store(X1 + 95 * S1 + pixel - S0, tau, (pixel >= S0) & (pixel < S0 + S1))
    tl.store(X2 + 95 * S2 + pixel - S0 - S1, tau, (pixel >= S0 + S1) & (pixel < S0 + S1 + S2))


@triton.jit
def drba_prepare_encoded(Encoded, Out, H: tl.constexpr, W: tl.constexpr,
                          SCALE: tl.constexpr, BLOCK: tl.constexpr):
    tl.static_assert(SCALE >= 2 and SCALE % 2 == 0 and H % SCALE == 0 and W % SCALE == 0)
    OW: tl.constexpr = W // SCALE
    COUNT: tl.constexpr = H * W // (SCALE * SCALE)
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pixel < COUNT
    channel = tl.program_id(1)
    value = reduce_plane(Encoded + channel * H * W, pixel, W, OW, SCALE, valid)
    tl.store(Out + (9 + channel) * COUNT + pixel, value, valid)
