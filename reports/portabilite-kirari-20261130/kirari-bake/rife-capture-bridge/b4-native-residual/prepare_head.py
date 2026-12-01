#!/usr/bin/env python3
"""Injecte la dernière sortie Vulkan B4 dans la sonde de tête déjà qualifiée."""

import argparse
import filecmp
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resident_cuda", type=Path)
    parser.add_argument("head_cuda", type=Path)
    parser.add_argument("resident_vulkan", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    words = 480 * 272 * 32
    ref = args.resident_cuda / "accumulated.f16"
    if ref.stat().st_size != 8 * words * 2 or args.resident_vulkan.stat().st_size != words * 2:
        parser.error("taille de coupe résiduelle incorrecte")
    with ref.open("rb") as stream:
        stream.seek(7 * words * 2)
        if stream.read() != (args.head_cuda / "activation.f16").read_bytes():
            parser.error("la dernière unité CUDA ne correspond pas à l’entrée CUDA de la tête")
    for name in ("expected-flow.f16", "expected-mask.f16"):
        if not filecmp.cmp(args.resident_cuda / name, args.head_cuda / name, shallow=False):
            parser.error(f"{name} diffère entre les deux captures CUDA")
    args.out.mkdir()
    (args.out / "activation.f16").symlink_to(args.resident_vulkan.resolve(strict=True))
    for name in ("expected-flow.f16", "expected-mask.f16", "accumulated.f16", "cuda_weights.u32", "bias.f32"):
        (args.out / name).symlink_to((args.head_cuda / name).resolve(strict=True))
    print("B4 : raccord CUDA corps → tête exact ; fixture Vulkan prête")


if __name__ == "__main__":
    main()
