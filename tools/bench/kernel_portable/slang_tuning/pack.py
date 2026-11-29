"""Prépare des poids FP16 par tuile K×N. Le biais FP32 reste à la fin."""
import argparse
from pathlib import Path

import numpy as np


def pack(raw, n=16, k=16, winograd=False, colonne=False, *, channels=64):
    filters = np.frombuffer(raw, dtype="<f2").reshape(channels, 3, 3, channels)
    if winograd:
        a, b, c = filters.transpose(1, 0, 2, 3).astype(np.float32)
        filters = np.stack((a, (a + b + c) * .5, (a - b + c) * .5, c), axis=2).astype("<f2")
    packed = filters.reshape(channels // n, n, -1, channels // k, k)
    layout = (2, 3, 0, 1, 4) if colonne else (2, 3, 0, 4, 1)
    return packed.transpose(layout).tobytes()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("entree", type=Path)
    p.add_argument("sortie", type=Path)
    p.add_argument("--winograd", action="store_true")
    p.add_argument("--colonne", action="store_true")
    p.add_argument("--n", type=int, default=16, choices=(8, 16))
    p.add_argument("--k", type=int, default=16, choices=(8, 16))
    args = p.parse_args()
    raw = args.entree.read_bytes()
    if len(raw) != 64 * 9 * 64 * 2 + 256:
        raise ValueError("Filtre KRSC ou biais du banc invalide")
    args.sortie.write_bytes(pack(raw[:-256], args.n, args.k, args.winograd, args.colonne) + raw[-256:])


if __name__ == "__main__":
    main()
