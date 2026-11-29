"""Encodeur RIFE, RGB NCHW FP16 vers quatre caractéristiques HWC."""
import triton
import triton.language as tl

from finish import _fp16


@triton.jit
def encode_layer(X, Weights, Bias, Y, H: tl.constexpr, W: tl.constexpr,
                 STAGE: tl.constexpr, BM: tl.constexpr, RGB_OFFSET: tl.constexpr = 0):
    """H/W sont les dimensions de la grille intermédiaire à demi-résolution."""
    positions = tl.program_id(0) * BM + tl.arange(0, BM)
    ox, oy = positions % W, positions // W
    channels = tl.arange(0, 16)
    acc = tl.full((BM, 16), 0.0, tl.float32)
    for tap in tl.range(9, num_stages=2):
        if STAGE == 0:
            x, y = 2 * ox + tap % 3 - 1, 2 * oy + tap // 3 - 1
            src = (channels[None, :] + RGB_OFFSET) * (4 * H * W) + (y[:, None] * (2 * W) + x[:, None])
            valid = (x >= 0) & (x < 2 * W) & (y >= 0) & (y < 2 * H)
            a = tl.load(X + src, valid[:, None] & (channels[None, :] < 3), 0)
        else:
            x, y = ox + tap % 3 - 1, oy + tap // 3 - 1
            src = (y[:, None] * W + x[:, None]) * 16 + channels[None, :]
            valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            a = tl.load(X + src, valid[:, None], 0)
        b = tl.load(Weights + (tap * 16 + channels[:, None]) * 16 + channels[None, :])
        acc = tl.dot(a, b, acc)

    value = _fp16(tl.clamp(acc + tl.load(Bias + channels)[None, :], -65504.0, 65504.0))
    if STAGE == 2:
        # Les seize canaux sont quatre groupes de quatre fonctionnalités,
        # un groupe par parité spatiale de la transposée.
        px = 2 * ox[:, None] + channels[None, :] // 4 % 2
        py = 2 * oy[:, None] + channels[None, :] // 8
        dst = (py * (2 * W) + px) * 4 + channels[None, :] % 4
    else:
        value = tl.where(value < 0, value * 0.20000000298023224, value)
        dst = positions[:, None] * 16 + channels[None, :]
    tl.store(Y + dst, value, (positions < H * W)[:, None])


@triton.jit
def encode_rgb_k32(X, Weights, Bias, Y, H: tl.constexpr, W: tl.constexpr, BM: tl.constexpr,
                    RGB_OFFSET: tl.constexpr):
    # La première couche a 27 couples prise/canal utiles. Le même
    # tenseur de poids précompilé alimente un seul produit K32.
    positions = tl.program_id(0) * BM + tl.arange(0, BM)
    k = tl.arange(0, 32)
    tap, rgb = k // 3, k % 3
    ox, oy = positions % W, positions // W
    ix = 2 * ox[:, None] + (tap % 3)[None, :] - 1
    iy = 2 * oy[:, None] + (tap // 3)[None, :] - 1
    valid = (positions[:, None] < H * W) & (ix >= 0) & (ix < 2 * W) & (iy >= 0) & (iy < 2 * H)
    src = (rgb[None, :] + RGB_OFFSET) * (4 * H * W) + iy * (2 * W) + ix
    a = tl.load(X + src, valid & (k[None, :] < 27), 0)
    out = tl.arange(0, 16)
    b = tl.load(Weights + (tap * 16 + rgb)[:, None] * 16 + out[None, :], k[:, None] < 27, 0)
    acc = tl.dot(a, b)
    value = _fp16(tl.clamp(acc + tl.load(Bias + out)[None, :], -65504.0, 65504.0))
    active = tl.where(value < 0, value * 0.20000000298023224, value)
    tl.store(Y + positions[:, None] * 16 + out[None, :], active, (positions < H * W)[:, None])
