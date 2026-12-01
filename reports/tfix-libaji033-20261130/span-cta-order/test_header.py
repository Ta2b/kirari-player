"""Vérifie que l'overlay est réversible vers les octets du noyau natif."""
from pathlib import Path
import sys

from header import END, MASK, REMAP, START, X, Y, generate


def test(raw):
    out = generate(raw)
    if out.count("blockIdx.") != 2:
        raise AssertionError("index physique résiduel dans la variante")
    start = out.index(START)
    body = out[start:-2]
    original = raw.decode()
    first = original.index(START)
    last = original.index(END, first)
    back = (body.replace(REMAP, X).replace(Y.replace("blockIdx.y", "by"), Y)
            .replace(MASK.replace("blockIdx.x", "bx"), MASK)
            .replace("convolution_reverse_tile", "convolution_tile")
            .replace(" convolution_reverse(Params p)", " convolution(Params p)"))
    if back != original[first:last]:
        raise AssertionError("modification autre que l'index logique")
    try:
        generate(raw + b"\n")
    except ValueError:
        pass
    else:
        raise AssertionError("source modifiée acceptée")


if __name__ == "__main__":
    test(Path(sys.argv[1]).read_bytes())
    print("Overlay et refus SHA : OK")
