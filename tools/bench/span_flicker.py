#!/usr/bin/env python3
"""SPAN flicker on still shots: before considering a fused or spatio-temporal model, measure whether frame-by-frame
upscaling makes what does not move vibrate.

  span_flicker.py VIDEO MODEL.onnx [MODEL.onnx...] [--pairs 40] [--size 960x540] [--provider cuda]

The pairs kept are held drawings (mean luminance difference below 0.7 of an 8-bit level) that are not exact
duplicates: only the compression noise separates them. For each pair, the mean difference between the two frames
upscaled by the model is compared with that of the bicubic ×2 upscaling of the same frames (ffmpeg plays no part:
numpy, Keys kernel a = -0.5): ratio 1, SPAN makes things vibrate no more than bicubic; above, it amplifies the
noise from one frame to the next. The models are the player's: RGB 1 × 3 × H × W as input, ×2 as output (fp16 or
fp32).

Output: per model, the mean ratio and the 95th percentile, and the upscaled mean difference in 8-bit levels.
Decision rule: a mean ratio above 1.5 on real episodes reopens the idea of a temporal SPAN; otherwise it stays
set aside."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "qualite"))
from modeles import session  # noqa: E402
from sources import bicubic2, frames  # noqa: E402


def held_pairs(images, count, level=0.7 / 255.0):
    cand = []
    for k in range(len(images) - 1):
        d = float(np.abs(images[k].mean(0) - images[k + 1].mean(0)).mean())
        if 0.0 < d <= level:
            cand.append(k)
    step = max(1, len(cand) // count) if cand else 1
    return cand[::step][:count]


def upscale(sess, img):
    inp = sess.get_inputs()[0]
    dtype = np.float16 if "float16" in inp.type else np.float32
    out = sess.run(None, {inp.name: img[None].astype(dtype)})[0]
    return np.clip(out[0].astype(np.float32), 0.0, 1.0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("models", nargs="+")
    p.add_argument("--pairs", type=int, default=40)
    p.add_argument("--size", default="960x540")
    p.add_argument("--frames", type=int, default=3000)
    p.add_argument("--provider", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    size = tuple(int(v) for v in a.size.split("x"))
    images = frames(a.video, size, a.frames)
    picked = held_pairs(images, a.pairs)
    if not picked:
        raise SystemExit("no pair of held drawings (non-zero difference under 0.7 level)")
    print(f"{len(picked)} held pairs out of {len(images)} frames, {size[0]}x{size[1]}")
    base = [float(np.abs(bicubic2(images[k + 1]) - bicubic2(images[k])).mean()) for k in picked]
    for model in a.models:
        sess = session(model, a.provider)
        ratios, levels = [], []
        for k, b in zip(picked, base):
            d = float(np.abs(upscale(sess, images[k + 1]) - upscale(sess, images[k])).mean())
            ratios.append(d / max(b, 1e-9))
            levels.append(255.0 * d)
        print(f"{os.path.basename(model):64s} mean ratio {np.mean(ratios):5.2f}  "
              f"95th percentile {np.percentile(ratios, 95):5.2f}  difference {np.mean(levels):.3f} level")
    return 0


if __name__ == "__main__":
    sys.exit(main())
