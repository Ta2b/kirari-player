#!/usr/bin/env python3
"""Banding of 16-bit snapshots.

Counts the plateaus of a dark gradient: on each row, a run of at least --run pixels of the same RGB code, in the
dark area (BT.2020 luminance of the PQ codes under the --dark threshold, in nits), bordered on both sides by a step
of a single 10-bit code (at most 64 out of 65,535). Output: plateaus per megapixel.

The threshold is in nits: dark gradients show between 0.5 and 20 nits, hence 20 nits by default (PQ code about
0.36). --dark-pq takes a PQ code instead (the old --dark 0.10 was 0.33 nit: it excluded almost all the useful
range).

  banding.py A.ppm [B.ppm …]                 plateaus of each image
  banding.py --compare A.ppm B.ppm [--max-ratio 1.10]
      ratio B / A (A: RGBA16 ring, B: RGB10A2); exit code 1 beyond --max-ratio.

The PPMs come from `kirari play … --snapshot=FILE --snapshot-at=S`, on the dark shots of
data/calibration/calibration.mkv, once with the default ring and once with --ring-rgb10a2.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import hdr  # noqa: E402

DARK_NITS = 20.0  # the dark zone: below this level, a step of one 10-bit code is visible

STEP_10BIT = 65535.0 / 1023.0  # one 10-bit code, in 16-bit codes


def read_ppm16(path):
    """16-bit codes (floats 0 to 65535) of a binary PPM of any maximum."""
    return hdr.read_ppm16(path, strict16=False) * 65535.0


def dark_code(nits=DARK_NITS):
    """The PQ code (0 to 1) of a level in nits: the threshold of bands()."""
    return float(hdr.nits_to_pq(nits))


def bands(image, run=16, dark=None):
    """Plateaus per megapixel; dark: threshold as a PQ code (0 to 1), DARK_NITS by default."""
    dark = dark_code() if dark is None else dark
    height, width, _ = image.shape
    # BT.2020 luminance is weighted in linear light (nits), then re-encoded in PQ to be compared with the
    # threshold: weighting the PQ codes themselves moved the selection away from the targeted zone on coloured
    # pixels.
    luma = hdr.linear_to_pq(hdr.pq_to_linear(image / 65535.0) @ hdr.LUMA_2020)
    count = 0
    for y in range(height):
        row = image[y]
        # Runs of identical codes on the line.
        change = np.any(row[1:] != row[:-1], axis=1)
        starts = np.concatenate(([0], np.nonzero(change)[0] + 1))
        ends = np.concatenate((starts[1:], [width]))
        for k in range(1, len(starts) - 1):
            a, b = starts[k], ends[k]
            if b - a < run or luma[y, a:b].max() >= dark:
                continue
            here = row[a]
            left = row[a - 1]
            right = row[b]
            dl = np.abs(here - left).max()
            dr = np.abs(here - right).max()
            if 0 < dl <= STEP_10BIT + 0.5 and 0 < dr <= STEP_10BIT + 0.5:
                count += 1
    return count * 1e6 / (width * height)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--compare", action="store_true", help="deux images : rapport B / A")
    parser.add_argument("--max-ratio", type=float, default=1.10)
    parser.add_argument("--run", type=int, default=16, help="longueur minimale d'un palier (pixels)")
    parser.add_argument("--dark", type=float, default=DARK_NITS, help="niveau maximal de la zone sombre, en nits (20)")
    parser.add_argument("--dark-pq", type=float, default=None, help="le même seuil en code PQ (0 à 1), prioritaire")
    args = parser.parse_args()
    dark = args.dark_pq if args.dark_pq is not None else dark_code(args.dark)
    values = [bands(read_ppm16(path), args.run, dark) for path in args.images]
    for path, value in zip(args.images, values):
        print(f"{path}\t{value:.1f} paliers par mégapixel")
    if args.compare:
        if len(values) != 2:
            parser.error("--compare demande deux images")
        ratio = values[1] / values[0] if values[0] > 0 else (1.0 if values[1] == 0 else float("inf"))
        print(f"rapport B / A : {ratio:.3f} (porte : {args.max_ratio})")
        return 1 if ratio > args.max_ratio else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
