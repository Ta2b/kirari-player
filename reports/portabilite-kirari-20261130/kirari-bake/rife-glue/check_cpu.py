#!/usr/bin/env python3
"""Exécute le C++ émis par Slang et vérifie l'ABI contre un oracle planarisé."""

import ctypes
import json
from pathlib import Path
import sys

import numpy as np


HEIGHT, WIDTH = 64, 96
SCALES = (8, 8, 4, 2)


def half(values):
    return values.astype(np.float16).astype(np.float32)


def bilinear(planes, fx, fy):
    height, width = planes.shape[1:]
    x = np.clip(fx, 0, width - 1)
    y = np.clip(fy, 0, height - 1)
    x0 = x.astype(np.int32)
    y0 = y.astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = x - x0.astype(np.float32), y - y0.astype(np.float32)
    upper = planes[:, y0, x0] * (1 - dx) + planes[:, y0, x1] * dx
    lower = planes[:, y1, x0] * (1 - dx) + planes[:, y1, x1] * dx
    return upper * (1 - dy) + lower * dy


def logical_reference(pair, encodes, outputs, stage, reduce):
    y, x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    flow = np.zeros((4, HEIGHT, WIDTH), dtype=np.float32)
    for k in range(stage):
        source = half(outputs[k])
        channels, height, width = source.shape
        # L'oracle matérialise DepthToSpace puis rééchantillonne les plans complets.
        crd = source.reshape(channels // 4, 2, 2, height, width)
        crd = crd.transpose(0, 3, 1, 4, 2).reshape(channels // 4, 2 * height, 2 * width)
        scale = SCALES[k]
        lifted = half(bilinear(crd, (x + .5) / scale - .5, (y + .5) / scale - .5))
        update = lifted[:4] * scale
        flow = update if k == 0 else half(flow + update)
    center_time = np.full((1, HEIGHT, WIDTH), pair[6, 0, 0], dtype=np.float32)
    a = (x + flow[0], y + flow[1])
    b = (x + flow[2], y + flow[3])
    assembled = np.concatenate((half(bilinear(pair[:3], *a)), half(bilinear(pair[3:6], *b)),
                                half(bilinear(half(encodes[0]), *a)), half(bilinear(half(encodes[1]), *b)),
                                center_time, lifted[4:], half(flow / reduce)))
    if reduce == 1:
        return assembled
    first = reduce // 2 - 1
    even = slice(first, None, reduce)
    odd = slice(first + 1, None, reduce)
    return half(((assembled[:, even, even] + assembled[:, even, odd]) +
                 (assembled[:, odd, even] + assembled[:, odd, odd])) * .25)


def packed(planes, pitch, cstep, is_float):
    channels, height, width = planes.shape
    area = height * width
    if pitch == 4 and is_float:
        result = np.full((channels // 4, cstep, 4), -173, dtype=np.float32)
        result[:, :area, :] = planes.reshape(channels // 4, 4, area).transpose(0, 2, 1)
    elif pitch:
        result = np.full((area, pitch), -173, dtype=np.float32)
        result[:, :channels] = planes.reshape(channels, area).T
    else:
        result = np.full((channels, cstep), -173, dtype=np.float32)
        result[:, :area] = planes.reshape(channels, area)
    return result.reshape(-1) if is_float else result.astype(np.float16).reshape(-1).view(np.uint16)


def address(array):
    return ctypes.c_void_p(array.ctypes.data)


def test_rounding(library):
    half_codes = np.arange(0x10000, dtype=np.uint16)
    representative = half_codes.view(np.float16).astype(np.float32)
    finite = representative[np.isfinite(representative)]
    positive = finite[~np.signbit(finite)]
    middles = (positive[1:] + positive[:-1]) * 0.5
    edges = np.concatenate([middles, np.nextafter(middles, -np.inf), np.nextafter(middles, np.inf),
                            np.array([65520, np.inf], dtype=np.float32)])
    input_ = np.concatenate((finite, edges, -edges))
    result = np.empty(input_.size, dtype=np.uint16)
    library.round_glue(address(input_), address(result), ctypes.c_size_t(input_.size))
    with np.errstate(over="ignore"):
        expected = input_.astype(np.float16).view(np.uint16)
    np.testing.assert_array_equal(result, expected)
    return int(result.size)


def test_layout(library, stage, reduce, pair, encodes, outputs, mode):
    f32 = mode.startswith("ncnn_f32")
    x_pitch = {"cuda_hwc": 32, "cuda_native_compact": 4}.get(mode, 0)
    output_area = HEIGHT * WIDTH // (reduce * reduce)
    x_cstep = output_area + 7
    pair_cstep = HEIGHT * WIDTH + 11
    enc_steps = (pair_cstep + 1, pair_cstep + 2)
    enc_pitch = 4 if x_pitch or mode == "ncnn_f32_pack4" else 0
    pitches = ([4, 4, 4, 4] if mode == "ncnn_f32_pack4" else
               [56 if x_pitch and i % 2 == 0 else 0 for i in range(4)])
    steps = [v.shape[1] * v.shape[2] + 5 + i for i, v in enumerate(outputs)]
    params = np.array([WIDTH, HEIGHT, reduce, stage, pair_cstep, *enc_steps, x_cstep, enc_pitch, x_pitch,
                       *SCALES, *pitches, *steps], dtype=np.uint32)
    channels = x_pitch or 28
    capacity = (output_area if x_pitch else x_cstep) * channels
    sentinel = np.float32(-173) if f32 else np.float16(-173).view(np.uint16)
    output = np.full(capacity + 13, sentinel, dtype=np.float32 if f32 else np.uint16)
    views = [packed(pair, 0, pair_cstep, False),
             *(packed(v, enc_pitch, stride, f32) for v, stride in zip(encodes, enc_steps, strict=True)),
             *(packed(v, pitch, stride, f32) for v, pitch, stride in zip(outputs, pitches, steps, strict=True)),
             output]
    sizes = np.array([v.size for v in views], dtype=np.uintp)
    library.run_glue(address(params), *(address(v) for v in views), address(sizes))

    reference = logical_reference(pair, encodes, outputs, stage, reduce)
    if x_pitch == 4:
        reference = reference[24:]
    if x_pitch == 32:
        reference = np.pad(reference, ((0, 4), (0, 0), (0, 0)))
    physical = packed(reference, x_pitch, x_cstep, f32)
    raw_dtype = np.uint32 if f32 else np.uint16
    np.testing.assert_array_equal(output[:capacity].view(raw_dtype), physical.view(raw_dtype),
                                  err_msg=f"{mode}, glue{stage}")
    np.testing.assert_array_equal(output[capacity:], sentinel)
    return int(reference.size)


def main():
    cuda, ncnn = (ctypes.CDLL(str(Path(arg).resolve())) for arg in sys.argv[1:])
    for dll in (cuda, ncnn):
        dll.run_glue.restype = None
        dll.round_glue.restype = None
    rng = np.random.default_rng(20261201)
    pair = half(rng.uniform(0, 1, (11, HEIGHT, WIDTH)).astype(np.float32))
    pair[6] = .875  # Les autres éléments du plan ne représentent pas l'instant CUDA.
    pair[6, 0, 0] = .375
    features = [rng.uniform(-1, 1, (4, HEIGHT, WIDTH)).astype(np.float32) for _ in range(2)]
    outputs = [rng.uniform(-1, 1, (52, HEIGHT // (2 * s), WIDTH // (2 * s))).astype(np.float32)
               for s in SCALES]
    cases = {}
    for stage, reduce in enumerate((8, 4, 2, 1), start=1):
        for mode, dll in (("cuda_planar", cuda), ("cuda_hwc", cuda),
                          ("ncnn_f32", ncnn), ("ncnn_f32_pack4", ncnn)):
            cases[f"glue{stage}_{mode}"] = test_layout(dll, stage, reduce, pair, features, outputs, mode)
    cases["glue4_cuda_native_compact"] = test_layout(cuda, 4, 1, pair, features, outputs, "cuda_native_compact")
    print(json.dumps({"gpu": False, "cases": cases, "values_exact": sum(cases.values()),
                      "half_rounding_values_exact": test_rounding(cuda)}, indent=2))


if __name__ == "__main__":
    main()
