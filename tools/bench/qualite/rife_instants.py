#!/usr/bin/env python3
"""What a time point derived from the pair's middle costs the image, rather than estimated by RIFE at that time
point, depending on the pair's motion (processor, ONNX Runtime).

  python3 -I tools/bench/qualite/rife_instants.py --video EXCERPT_1080P.mkv --reseau rife_v4.22_lite.onnx

The player estimates the middle of each pair; below kSingleRunMotion720 (15 px at 720p), the other time points are
derived from it (warp_blend_at: each point in a straight line, mask moved by the blend law), above it RIFE runs
again at each time point. This bench measures, on a real episode, the difference between the two, pair by pair:
in a sequence of four all-different 1080p frames (k to k+3, anime animated "on ones"), k and k+3 form the pair,
k+1 and k+2 are the truths at t = 1/3 and 2/3. The motion is estimated at 720p (kRifeMotionHeight) then brought
up to 1080p, as in rife_taille.py. For each time point: PSNR of RIFE at the time point and of the time point
derived from the middle against the real frame, and the worst 64 × 64 block. The displacement the derivation
extends is 2·|t − ½| times the pair's motion (99.9th percentile of |flow| at the middle, in 720p pixels): the
"prolongé" column.

Needs python3 with numpy, onnx, onnxruntime, and ffmpeg. Background: docs/interpolation.md.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesures  # noqa: E402
import modeles  # noqa: E402
import rife_taille as rt  # noqa: E402

BLEND_LAW_B = 2.591  # kBlendLawB (kernels/spec/warp.h) ; A = 1, C = 0
MASK_EPSILON = 1e-4
CUT = 0.12  # mean difference beyond which two frames belong to different shots (sources.windows)


def estimate_at(sess, names, a, b, t, align, motion_height=rt.REFERENCE):
    """RIFE's flow (4 planes) and mask at t, brought up to the size of the two frames."""
    _, height, width = a.shape
    sh = min(motion_height, height)
    sw = min(width, max(2, int(round(width * sh / height / 2)) * 2))
    if (sh, sw) == (height, width):
        sa, sb = a, b
    else:
        sa, sb = rt.resize(a, sw, sh, rt._area_axis), rt.resize(b, sw, sh, rt._area_axis)
    (pa, (top, left)), (pb, _) = modeles.pad(sa, align), modeles.pad(sb, align)
    x = modeles.rife_input(pa, pb, t, 11).astype(np.float16)
    _, flow, mask = sess.run(names, {sess.get_inputs()[0].name: x})
    window = (slice(None), slice(top, top + sh), slice(left, left + sw))
    flow = flow[0].astype(np.float32)[window]
    mask = 1.0 / (1.0 + np.exp(-mask[0].astype(np.float32)[window]))
    biggest = float(np.percentile(np.abs(flow).max(0), 99.9))
    if (sh, sw) == (height, width):
        return flow, mask, biggest
    up = rt.resize(flow, width, height, rt._linear_axis)
    up[0::2] *= width / sw
    up[1::2] *= height / sh
    return up, rt.resize(mask, width, height, rt._linear_axis), biggest


def blend_at(a, b, flow, mask, t):
    """warp_blend_at (kernels/spec/warp.h): time point t from the middle's motion."""
    mx = (1 - t) * flow[0] + t * flow[2]
    my = (1 - t) * flow[1] + t * flow[3]
    planes = rt.warp(np.concatenate([flow, mask]), -mx, -my)  # flow and mask read where the point was at the
                                                              # middle
    dx, dy = planes[2] - planes[0], planes[3] - planes[1]
    mm = np.clip(planes[4:5], MASK_EPSILON, 1 - MASK_EPSILON)
    logit = np.log(mm / (1 - mm)) + BLEND_LAW_B * np.log((1 - t) / t)
    m = 1.0 / (1.0 + np.exp(-logit))
    return np.clip(rt.warp(a, -t * dx, -t * dy) * m + rt.warp(b, (1 - t) * dx, (1 - t) * dy) * (1 - m), 0, 1)


def quadruples(frames, count):
    """count sequences k..k+3 of all-different frames of one shot, spread over the excerpt."""
    from sources import differs
    cand = []
    for k in range(len(frames) - 3):
        win = frames[k:k + 4]
        if all(differs(win[i], win[i + 1]) for i in range(3)) and float(np.abs(win[0] - win[3]).mean()) < CUT:
            cand.append(k)
    return [(k, frames[k:k + 4]) for k in cand[::max(1, len(cand) // count)][:count]]


def measure(sess, names, align, win):
    a, b = win[0], win[3]
    mid_flow, mid_mask, biggest = estimate_at(sess, names, a, b, 0.5, align)
    row = {"mouvement_720": biggest}
    for i, t in ((1, 1 / 3), (2, 2 / 3)):
        flow, mask, _ = estimate_at(sess, names, a, b, t, align)
        exact = rt.blend(a, b, flow, mask)
        derived = blend_at(a, b, mid_flow, mid_mask, t)
        row[f"rife_{i}"] = mesures.psnr(win[i], exact)
        row[f"deduit_{i}"] = mesures.psnr(win[i], derived)
        row[f"pire_bloc_rife_{i}"] = rt.worst_block(win[i], exact)
        row[f"pire_bloc_deduit_{i}"] = rt.worst_block(win[i], derived)
    return row


def summary(rows):
    lines = ["| Mouvement (720p) | prolongé à t = ⅓ | Instants | RIFE (dB) | Déduit − RIFE : moyenne | pire | "
             "Pire bloc, écart moyen |", "|---|---:|---:|---:|---:|---:|---:|"]
    edges = (0, 15, 30, 45, 60, 90, 1e9)
    for lo, hi in zip(edges, edges[1:]):
        group = [r for r in rows if lo <= r["mouvement_720"] < hi]
        if not group:
            continue
        delta = [r[f"deduit_{i}"] - r[f"rife_{i}"] for r in group for i in (1, 2)]
        block = [r[f"pire_bloc_deduit_{i}"] - r[f"pire_bloc_rife_{i}"] for r in group for i in (1, 2)]
        rife = np.mean([r[f"rife_{i}"] for r in group for i in (1, 2)])
        label = f"{lo} à {hi} px" if hi < 1e9 else f"{lo} px et plus"
        span = f"{lo / 3:.0f} à {hi / 3:.0f} px" if hi < 1e9 else f"{lo / 3:.0f} px et plus"
        lines.append(f"| {label} | {span} | {len(delta)} | {rife:.2f} | {np.mean(delta):+.2f} | {min(delta):+.2f} "
                     f"| {np.mean(block):+.2f} |".replace(".", ","))
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--video", required=True, help="un extrait 1080p (24 i/s)")
    p.add_argument("--reseau", action="append", required=True, help="un RIFE livré (11 plans), plusieurs possibles")
    p.add_argument("--suites", type=int, default=40)
    p.add_argument("--images", type=int, default=740, help="images lues au début de l'extrait")
    p.add_argument("--json")
    p.add_argument("--md")
    args = p.parse_args()
    wins = quadruples(rt.decode(args.video, args.images), args.suites)
    results, text = {}, ""
    for path in args.reseau:
        name = os.path.basename(path)
        sess, names = rt.motion_session(path)
        align = modeles.ALIGN
        rows = []
        for k, win in wins:
            rows.append({"image": k, **measure(sess, names, align, win)})
            print(name, json.dumps({key: round(v, 2) if isinstance(v, float) else v for key, v in rows[-1].items()}),
                  flush=True)
        results[name] = rows
        text += f"\n## {name}\n\n{len(rows)} paires (k, k + 3), instants 1/3 et 2/3\n\n" + summary(rows)
    print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as out:
            json.dump(results, out, indent=1)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as out:
            out.write(text)


if __name__ == "__main__":
    main()
