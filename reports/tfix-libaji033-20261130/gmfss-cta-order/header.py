"""Imprime un overlay de l'en-tête exact 6a7fe; aucun fichier produit modifié."""
import argparse
import hashlib
from pathlib import Path
import sys

SHA = "1feb0bfe95dd46ddc9d3ad8b8f3e4785233bff04774a04e9d7be9dcf3647c60f"
DECL = "bool Ahead = false, bool Batch = false>\n__global__ void __launch_bounds__(kThreads, 2) conv_kernel"
COORD = "  const int ty0 = static_cast<int>(blockIdx.y) * kWarps * Rows, tx0 = static_cast<int>(blockIdx.x) * kTW;"
REMAP = """  static_assert(!ReverseSpatial || (!Batch && Rows == 1 && I == In::kNhwc && O == Out::kNhwc),
                "remap restreint au consommateur GMFSS du banc");
  const int by = ReverseSpatial ? static_cast<int>(gridDim.y - 1 - blockIdx.y) : static_cast<int>(blockIdx.y);
  const int bx = ReverseSpatial ? static_cast<int>(gridDim.x - 1 - blockIdx.x) : static_cast<int>(blockIdx.x);
  const int ty0 = by * kWarps * Rows, tx0 = bx * kTW;"""


def generate(raw):
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("en-tête différent de 6a7fe")
    src = raw.decode()
    assert src.count(DECL) == src.count(COORD) == 1
    return src.replace(DECL, DECL.replace("bool Batch = false>", "bool Batch = false, bool ReverseSpatial = false>"), 1).replace(COORD, REMAP, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("header", type=Path)
    args = p.parse_args()
    sys.stdout.write(generate(args.header.read_bytes()))


if __name__ == "__main__":
    main()
