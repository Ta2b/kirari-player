"""Range les poids constants KRSC en tuiles [dy,dx,k,n][K,N] pour CoopMat.Load."""
from pathlib import Path
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poids", type=Path)
    parser.add_argument("sortie", type=Path)
    parser.add_argument("--k", type=int, default=16, choices=(8,16))
    parser.add_argument("--n", type=int, default=16, choices=(8,16))
    args = parser.parse_args()
    raw = args.poids.read_bytes()
    kernel_bytes = 64 * 9 * 64 * 2
    if len(raw) != kernel_bytes + 64 * 4:
        raise ValueError("Poids KRSC FP16 et biais FP32 attendus")
    src = np.frombuffer(raw[:kernel_bytes],dtype="<u2").reshape(64//args.n,args.n,9,64//args.k,args.k)
    packed = src.transpose(2,3,0,4,1).tobytes()
    args.sortie.write_bytes(packed+raw[kernel_bytes:])


if __name__ == "__main__":
    main()
