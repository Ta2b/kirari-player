"""Transposée B2 avec réutilisation de l'entrée entre phases horizontales."""

from dataclasses import replace
from functools import partial

import triton
import triton.language as tl

RGB_HEAD_CHANNELS = 5 * 4


@triton.jit
def up_tile(Image, x, y, channel, H: tl.constexpr, W: tl.constexpr, CIN: tl.constexpr):
    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    address = (y * W + x[:, None]) * CIN + channel[None, :]
    return tl.load(Image + address, valid[:, None] & (channel[None, :] < CIN), 0)


@triton.jit
def drba_up_pairs(
    Image, Weights, Bias, Out, H: tl.constexpr, W: tl.constexpr, CIN: tl.constexpr,
    COUT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    GROUPS: tl.constexpr = triton.cdiv(CIN, BK)
    KP: tl.constexpr = GROUPS * BK
    NP: tl.constexpr = triton.cdiv(COUT, BN) * BN
    row = tl.program_id(2)
    y, py = row // 2, row % 2
    x = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    lane_k = tl.arange(0, BK)
    even = tl.zeros((BM, BN), tl.float32)
    odd = tl.zeros((BM, BN), tl.float32)

    # Les deux phases de sortie adjacentes partagent leur prise centrale.
    for tile in tl.range(2 * GROUPS, num_stages=2):
        dy = tile // GROUPS
        channel = (tile % GROUPS) * BK + lane_k
        iy = y + py - 1 + dy
        left = up_tile(Image, x - 1, iy, channel, H, W, CIN)
        center = up_tile(Image, x, iy, channel, H, W, CIN)
        right = up_tile(Image, x + 1, iy, channel, H, W, CIN)
        offset = ((py * 8 + dy * 2) * KP + channel[:, None]) * NP + n[None, :]
        even = tl.dot(left, tl.load(Weights + offset), even, out_dtype=tl.float32)
        odd = tl.dot(center, tl.load(Weights + offset + 4 * KP * NP), odd, out_dtype=tl.float32)
        even = tl.dot(center, tl.load(Weights + offset + KP * NP), even, out_dtype=tl.float32)
        odd = tl.dot(right, tl.load(Weights + offset + 5 * KP * NP), odd, out_dtype=tl.float32)

    bias = tl.load(Bias + n)[None, :]
    values = tl.interleave(tl.trans((even + bias).to(tl.float16)),
                           tl.trans((odd + bias).to(tl.float16)))
    output_x = 2 * tl.program_id(0) * BM + tl.arange(0, 2 * BM)
    address = (n[:, None] * H * 2 + row) * W * 2 + output_x[None, :]
    tl.store(Out + address, values, (n[:, None] < COUT) & (output_x[None, :] < 2 * W))


def up_pairs_spec(layer):
    grid = (triton.cdiv(layer.w, layer.bm), triton.cdiv(layer.cout, layer.bn), 2 * layer.h)
    return layer.label, drba_up_pairs, grid, layer.constants


def bind_up_pairs(layer, original):
    from body_bench import OPTIONS

    _, function, grid, constants = up_pairs_spec(layer)
    return partial(function[grid], *original.args, **constants, **OPTIONS)


def rgb_head_layer(layer):
    return replace(layer, cout=RGB_HEAD_CHANNELS)


def rgb_head_weights(layer, weights, bias):
    # Les phases et les prises restent dans le même ordre. Seule la foulée N est réduite.
    n = triton.cdiv(RGB_HEAD_CHANNELS, layer.bn) * layer.bn
    return weights[..., :n].copy(), bias[:n].copy()
