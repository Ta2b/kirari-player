#!/usr/bin/env python3
"""Vérifie la coupe CUDA entre les nœuds 66 et 67 et injecte le candidat Slang."""

import argparse
import filecmp
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stride2_cuda", type=Path)
    parser.add_argument("residual_cuda", type=Path)
    parser.add_argument("stride2_vulkan", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    words = 480 * 272 * 32
    expected = args.stride2_cuda / "accumulated.f16"
    if expected.stat().st_size != words * 2 or args.stride2_vulkan.stat().st_size != words * 2:
        parser.error("taille de la coupe B4 incorrecte")
    if not filecmp.cmp(expected, args.residual_cuda / "activation.f16", shallow=False):
        parser.error("la sortie CUDA du nœud 66 diffère de l’entrée du nœud 67")
    for name in ("expected-flow.f16", "expected-mask.f16"):
        if not filecmp.cmp(args.stride2_cuda / name, args.residual_cuda / name, shallow=False):
            parser.error(f"{name} diffère entre les deux captures CUDA")
    args.out.mkdir()
    (args.out / "activation.f16").symlink_to(args.stride2_vulkan.resolve(strict=True))
    for name in ("accumulated.f16", "cuda_weights.u32", "bias.f32"):
        (args.out / name).symlink_to((args.residual_cuda / name).resolve(strict=True))
    print("B4 : raccord CUDA 66 → 67 exact ; fixture Vulkan prête")


if __name__ == "__main__":
    main()
