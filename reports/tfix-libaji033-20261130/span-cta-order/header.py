"""Surcouche du seul consommateur FP16 F(2,3) C64 Flat/L1, sans modifier la source."""
import argparse
import hashlib
from pathlib import Path
import sys

SHA = "666dc7baf6ee2573dc71f11fdc39d3e75f2b5df176e07e86ecb8861e90776d6b"
START = "template <int C, bool Gate, bool Flat, bool Cat, bool L1Input = false, bool DirectRelu = false>\n"
END = "\ntemplate <int C>\n__global__"
X = "  const int x0 = static_cast<int>(blockIdx.x) * kWidth;"
Y = "  const int y0 = (p.y0 & ~(kHeight - 1)) + static_cast<int>(blockIdx.y) * kHeight;"
MASK = "    const unsigned tile = row * gridDim.x + blockIdx.x;"
REMAP = (
    "  static_assert(C == 64 && !Gate && Flat && !Cat && L1Input && !DirectRelu);\n"
    "  const unsigned bx = span_cta::reverse_axis(blockIdx.x, gridDim.x);\n"
    "  const unsigned by = span_cta::reverse_axis(blockIdx.y, gridDim.y);\n"
    "  const int x0 = static_cast<int>(bx) * kWidth;"
)


def generate(raw):
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("en-tête différent de 6a7fe551")
    src = raw.decode()
    start = src.index(START)
    end = src.index(END, start)
    body = src[start:end]
    for needle in (X, Y, MASK, " convolution(Params p)"):
        if body.count(needle) != 1:
            raise ValueError(f"ancre non unique : {needle}")
    if body.count("convolution_tile") != 2 or body.count("blockIdx.") != 3:
        raise ValueError("dispatch spatial imprévu")
    body = (body.replace(X, REMAP).replace(Y, Y.replace("blockIdx.y", "by"))
            .replace(MASK, MASK.replace("blockIdx.x", "bx"))
            .replace("convolution_tile", "convolution_reverse_tile")
            .replace(" convolution(Params p)", " convolution_reverse(Params p)"))
    return ('#pragma once\n#include "gpu/cuda/backend/span_native_wino_vertical.cuh"\n'
            '#include "cta_geometry.h"\n'
            'namespace kirari::gpu::cuda::span_native::vertical {\n' + body + '}\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    sys.stdout.write(generate(parser.parse_args().source.read_bytes()))
