#!/usr/bin/env python3
"""Does this snapshot of the player show ffmpeg's testsrc2? A black picture or the preparation screen also makes a
file that is not empty.

  python3 -I tools/release/check-test-pattern.py SHOT.ppm WIDTHxHEIGHT    (the clip's size)

testsrc2 is six vertical bands, red, green, yellow, blue, magenta and cyan, under a clock and moving shapes: most
points of each band must have its colour. The window's black bars around the clip are left out."""
import sys

BANDS = ("red", "green", "yellow", "blue", "magenta", "cyan")
COLORS = ((1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1))
POINTS = 40  # per band and per axis


def read_ppm(path):
    with open(path, "rb") as f:
        magic, size, depth = f.readline().strip(), f.readline().split(), f.readline().strip()
        if magic != b"P6" or len(size) != 2 or depth != b"255":
            sys.exit(f"{path}: not an 8-bit PPM as the player writes it")
        width, height = int(size[0]), int(size[1])
        data = f.read()
    if len(data) != 3 * width * height:
        sys.exit(f"{path}: {len(data)} bytes for {width}x{height}")
    return width, height, data


def shares(width, height, data, clip_width, clip_height):
    """For each band, the share of its points that have its colour."""
    scale = min(width / clip_width, height / clip_height)
    shown_w, shown_h = clip_width * scale, clip_height * scale
    left, top = (width - shown_w) / 2, (height - shown_h) / 2
    out = []
    for band, color in enumerate(COLORS):
        good = 0
        for i in range(POINTS):
            for j in range(POINTS):
                x = int(left + shown_w * (band + 0.1 + 0.8 * (i + 0.5) / POINTS) / len(COLORS))
                y = int(top + shown_h * (j + 0.5) / POINTS)
                at = 3 * (y * width + x)
                good += tuple(int(v > 127) for v in data[at:at + 3]) == color
        out.append(good / POINTS**2)
    return out


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    clip = [int(v) for v in argv[1].split("x")]
    found = dict(zip(BANDS, shares(*read_ppm(argv[0]), *clip)))
    said = ", ".join(f"{name} {100 * share:.0f} %" for name, share in found.items())
    if min(found.values()) <= 0.5:
        sys.exit(f"{argv[0]}: the test pattern is not there ({said})")
    print(f"test pattern: {said}")


if __name__ == "__main__":
    main(sys.argv[1:])
