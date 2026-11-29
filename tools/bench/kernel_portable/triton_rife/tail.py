"""Seconde convolution et transposée finale avec flot et masque de RIFE."""
import triton
import triton.language as tl

from finish import _fp16


@triton.jit
def conv_second(X, Weights, Bias, Y, H: tl.constexpr, W: tl.constexpr,
                TILE: tl.constexpr):
    """H et W sont la hauteur et la largeur de sortie, au quart de l’image."""
    p = tl.program_id(0) * TILE + tl.arange(0, TILE)
    k = tl.arange(0, 16)
    n = tl.arange(0, 32)
    acc = tl.full((TILE, 32), 0.0, tl.float32)
    for tap in tl.range(9, num_stages=2):
        x = (p % W) * 2 - 1 + tap % 3
        y = (p // W) * 2 - 1 + tap // 3
        valid = (x >= 0) & (x < W * 2) & (y >= 0) & (y < H * 2)
        a = tl.load(X + (y[:, None] * (2 * W) + x[:, None]) * 16 + k[None, :], valid[:, None], 0)
        b = tl.load(Weights + (tap * 16 + k[:, None]) * 32 + n[None, :])
        acc = tl.dot(a, b, acc)
    v = _fp16(tl.clamp(acc + tl.load(Bias + n)[None, :], -65504.0, 65504.0))
    out = tl.where(v < 0, v * 0.20000000298023224, v)
    tl.store(Y + p[:, None] * 32 + n[None, :], out, (p < H * W)[:, None])


@triton.jit
def transpose_motion(X, Weights, Bias, Previous, Flow, Mask,
                     H: tl.constexpr, W: tl.constexpr, TILE: tl.constexpr):
    """Transposée 4×4 à pas 2, puis DepthToSpace CRD et sorties de mouvement."""
    p = tl.program_id(0) * TILE + tl.arange(0, TILE)
    phase = tl.program_id(1)
    py, px = phase // 2, phase % 2
    c = tl.arange(0, 32)
    acc = tl.full((TILE, 32), 0.0, tl.float32)
    for tap in tl.range(4, num_stages=2):
        x = p % W + px - 1 + tap % 2
        y = p // W + py - 1 + tap // 2
        valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        a = tl.load(X + (y[:, None] * W + x[:, None]) * 32 + c[None, :], valid[:, None], 0)
        b = tl.load(Weights + ((phase * 4 + tap) * 32 + c[:, None]) * 32 + c[None, :])
        acc = tl.dot(a, b, acc)

    bias = tl.load(Bias + c)
    z = _fp16(tl.clamp(acc + bias[None, :], -65504.0, 65504.0))
    # Sépare les 16 composantes du flot des quatre logits de masque.
    flow_z, extra_z = tl.split(tl.permute(tl.reshape(z, (TILE, 2, 16)), (0, 2, 1)))
    logits = tl.gather(extra_z, tl.full((TILE, 4), 0, tl.int32) + tl.arange(0, 4)[None, :], 1)
    code = tl.arange(0, 16)[None, :]
    final_x = (p[:, None] % W) * 4 + 2 * px + code % 2
    final_y = (p[:, None] // W) * 4 + 2 * py + code % 4 // 2
    pixel = final_y * (4 * W) + final_x
    inside = (p < H * W)[:, None]
    previous = tl.load(Previous + pixel * 4 + code // 4, inside, 0).to(tl.float32)
    tl.store(Flow + code // 4 * (16 * H * W) + pixel, previous + flow_z, inside)
    mask_code = tl.arange(0, 4)[None, :]
    ix = (p[:, None] % W) * 4 + 2 * px + mask_code % 2
    iy = (p[:, None] // W) * 4 + 2 * py + mask_code // 2
    tl.store(Mask + iy * (4 * W) + ix, tl.div_rn(1.0, 1.0 + tl.exp(-logits)), inside)
