"""Préparation du trio DistilDRBA et compilation des noyaux d'entrée et de sortie."""

import argparse
from functools import partial
from pathlib import Path

import triton

from body_bench import Layer, OPTIONS, compile_kernel, read_model
from encode import encode_conv, encode_transpose_pairs
from finish import finish_motion, finish_rgb_tile, finish_rgb_tile_pairs
from prep import drba_prepare_encoded, drba_prepare_images, drba_refresh_time


H, W = 1088, 1920
TILE = 128
ENC_TILE = 64
ENC_CHANNELS = dict(bm=ENC_TILE, bn=16, bk=16)


def read_encoder(path, height=H, width=W):
    eh, ew = height // 4, width // 4
    layers = (
        Layer("enc_image", eh, ew, 3, 16, stride=2, planar=True, **ENC_CHANNELS),
        Layer("enc_same", eh // 2, ew // 2, 16, 16, **ENC_CHANNELS),
        Layer("enc_same", eh // 2, ew // 2, 16, 16, **ENC_CHANNELS),
        Layer("enc_up", eh // 2, ew // 2, 16, 16, up=True, **ENC_CHANNELS),
    )
    return [(weights, bias) for weights, bias, _ in read_model(path, layers, batch=3)]


def image_specs(height=H, width=W, *, separate_time=False):
    for index, scale in enumerate((16, 8, 4)):
        grid = (triton.cdiv(height * width // (scale * scale), TILE), 9 if separate_time else 10, 1)
        time_channel = -1 if separate_time else (57 if index == 0 else 95)
        yield (f"images{index}", drba_prepare_images, grid,
               dict(H=height, W=width, SCALE=scale, TIME_CHANNEL=time_channel, BLOCK=TILE))


def time_spec(height, width):
    count = sum(height * width // scale**2 for scale in (16, 8, 4))
    return ("distil_time", drba_refresh_time, (triton.cdiv(count, TILE), 1, 1),
            dict(H=height, W=width, BLOCK=TILE))


def encoded_specs(height=H, width=W):
    eh, ew = height // 4, width // 4
    for index, scale in enumerate((4, 2)):
        grid = (triton.cdiv(eh * ew // (scale * scale), TILE), 48, 1)
        yield (f"encoded{index}", drba_prepare_encoded, grid,
               dict(H=eh, W=ew, SCALE=scale, BLOCK=TILE))


def encoder_specs(height=H, width=W):
    eh, ew = height // 4, width // 4
    grid = (triton.cdiv(eh * ew // 4, ENC_TILE), 3, 1)
    yield ("enc_image", encode_conv, grid, dict(H=eh, W=ew, CHANNELS=3, STRIDE=2, BLOCK=ENC_TILE))
    yield ("enc_same", encode_conv, grid, dict(H=eh // 2, W=ew // 2, CHANNELS=16, STRIDE=1, BLOCK=ENC_TILE))
    yield ("enc_up", encode_transpose_pairs, (triton.cdiv(ew // 2, ENC_TILE), eh // 2, 6),
           dict(H=eh // 2, W=ew // 2, BLOCK=ENC_TILE))


def finish_specs(height=H, width=W, *, paired_rows=False):
    constants = dict(H=height, W=width, S=4, PITCH=0, BLOCK=TILE)
    kernel, rows = (finish_rgb_tile_pairs, 2) if paired_rows else (finish_rgb_tile, 1)
    yield "distil_rgb", kernel, (triton.cdiv(width, TILE), height // rows, 1), constants
    yield "distil_motion", finish_motion, (triton.cdiv(height * width // 2, TILE), 1, 1), constants


def bind(spec, *buffers):
    _, kernel, grid, constants = spec
    return partial(kernel[grid], *buffers, **constants, **OPTIONS)


def prepare_steps(pairs, x, weights):
    import torch

    height, width = pairs.shape[-2:]
    eh, ew = height // 4, width // 4
    encoder_input = x[2][:9].view(3, 3, eh, ew)
    encoder_output = x[2][9:57].view(3, 16, eh, ew)
    a = torch.empty((3, eh // 2, ew // 2, 16), dtype=torch.float16, device="cuda")
    b = torch.empty_like(a)
    stages = [(torch.as_tensor(w, device="cuda"), torch.as_tensor(bias, device="cuda")) for w, bias in weights]
    entry, same, up = encoder_specs(height, width)
    return [
        *(bind(spec, pairs[0], pairs[1], dest) for spec, dest in zip(image_specs(height, width), x, strict=True)),
        bind(entry, encoder_input, *stages[0], a),
        bind(same, a, *stages[1], b),
        bind(same, b, *stages[2], a),
        bind(up, a, *stages[3], encoder_output),
        *(bind(spec, encoder_output, dest) for spec, dest in zip(encoded_specs(height, width), x[:2], strict=True)),
    ]


def aot(destination, architecture):
    destination.mkdir(parents=True, exist_ok=True)
    for label, kernel, grid, constants in (*image_specs(), *encoded_specs(), *encoder_specs(), *finish_specs()):
        compiled, extension = compile_kernel(kernel, constants, architecture)
        (destination / f"{label}.{extension}").write_bytes(compiled.asm[extension])
        print(label, compiled.name, grid, compiled.metadata.num_warps * compiled.metadata.warp_size,
              compiled.metadata.shared)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("architecture", choices=("sm89", "gfx1152"))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    aot(args.destination, args.architecture)
