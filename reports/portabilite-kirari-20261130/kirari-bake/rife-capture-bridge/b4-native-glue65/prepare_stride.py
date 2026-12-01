#!/usr/bin/env python3
"""Vérifie le double raccord CUDA du nœud 65 et branche la sortie Vulkan sur le nœud 66."""

import argparse
import filecmp
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glue_cuda", type=Path)
    parser.add_argument("stride_cuda", type=Path)
    parser.add_argument("head_cuda", type=Path)
    parser.add_argument("glue_vulkan", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not filecmp.cmp(args.glue_cuda / "accumulated.f16",
                       args.stride_cuda / "activation.f16", shallow=False):
        parser.error("la sortie CUDA du nœud 65 diffère de l’entrée du nœud 66")
    expected = args.head_cuda / "accumulated.f16"
    with (args.glue_cuda / "bias.f32").open("rb") as stream:
        stream.seek(2 * 16 * 4)
        if stream.read() != expected.read_bytes():
            parser.error("le flot compact CUDA du nœud 65 diffère de l’entrée de la tête")
    for folder in (args.stride_cuda, args.head_cuda):
        for name in ("expected-flow.f16", "expected-mask.f16"):
            if not filecmp.cmp(args.glue_cuda / name, folder / name, shallow=False):
                parser.error(f"{name} diffère entre les captures CUDA")
    args.out.mkdir()
    (args.out / "activation.f16").symlink_to((args.glue_vulkan / "to66.f16").resolve(strict=True))
    for name in ("accumulated.f16", "cuda_weights.u32", "bias.f32", "expected-flow.f16", "expected-mask.f16"):
        (args.out / name).symlink_to((args.stride_cuda / name).resolve(strict=True))
    print("B4 : raccords CUDA colle → conv et colle → tête exacts")


if __name__ == "__main__":
    main()
