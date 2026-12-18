#!/usr/bin/env python3
"""Side-by-side video of held drawings smoothed ("Smooth held drawings", smooth_hold_u of
src/chain/run/rife_plan.h) by RIFE and by GMFSS Fortuna Union: the use GMFSS is recommended for (between two
distinct drawings of an anime animated on twos or threes), where no real intermediate frame exists. Only the eye
judges.

  python3 -I tools/bench/quality/gmfss_held.py --video EXCERPT_1080P.mkv --gmfss roue/vsgmfss_fortuna \\
      --network rife_v4.25.onnx --start 160 --images 140 --output tenus.mp4

A drawing held for n frames (2 to 6, like kSmoothMaxHold) followed by another drawing of the same shot: the
frame of rank r of the hold becomes time point r/n between the two drawings. A frame that changes on every frame,
a longer pose or a cut stays as is. Everything happens at the working size (720p); the output puts RIFE on the
left, GMFSS on the right (960 × 540 each), at real speed, then the same thing slowed down by half.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gmfss_instants as gi  # noqa: E402
import rife_size as rt  # noqa: E402
from sources import differs  # noqa: E402

MAX_HOLD = 6  # kSmoothMaxHold
CUT = 0.12


def decode(video, first, count, height):
    width = int(round(1920 * height / 1080 / 2)) * 2
    chain = f"trim=start_frame={first},setpts=PTS-STARTPTS,scale={width}:{height}:flags=area"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", chain, "-frames:v", str(count),
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)
    return [f.transpose(2, 0, 1).astype(np.float32) / 255.0 for f in frames]


def plan(frames):
    """For each frame: None (as is) or (start of the drawing, start of the next one, u)."""
    starts = [0] + [i for i in range(1, len(frames)) if differs(frames[i - 1], frames[i])]
    out = [None] * len(frames)
    for d, nxt in zip(starts, starts[1:]):
        hold = nxt - d
        if not 2 <= hold <= MAX_HOLD or float(np.abs(frames[d] - frames[nxt]).mean()) > CUT:
            continue
        for r in range(1, hold):
            out[d + r] = (d, nxt, r / hold)
    return out


def slow_plan(frames, factor):
    """Slow motion ×factor between distinct drawings (holds removed, like a deduplication): each drawing, then
    factor − 1 time points towards the next one; a cut keeps the drawing alone. List of (frame index, None) or
    (drawing, next, u)."""
    starts = [0] + [i for i in range(1, len(frames)) if differs(frames[i - 1], frames[i])]
    out = []
    for d, nxt in zip(starts, starts[1:]):
        out.append((d, None))
        if float(np.abs(frames[d] - frames[nxt]).mean()) <= CUT:
            out += [(None, (d, nxt, k / factor)) for k in range(1, factor)]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--video", required=True)
    p.add_argument("--gmfss", required=True)
    p.add_argument("--network", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--images", type=int, default=120)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--device", default="cpu")
    p.add_argument("--new-union", help="the train_log/ of the \"new union model\": old union on the left, new on the right")
    p.add_argument("--slow-motion", type=int, default=0,
                   help="×N slow motion between distinct drawings: RIFE on the left, on the right a union fusion in the "
                        "middle then RIFE on each half pair (N even)")
    p.add_argument("--right", choices=("melange", "union", "ifnet_rife"), default="melange",
                   help="with --slow-motion: on the right the blend (union in the middle + RIFE) or union at each instant; "
                   "ifnet_rife puts union on the left and, on the right, union with its IFNet replaced by RIFE")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    import torch

    torch.set_grad_enabled(False)
    frames = decode(args.video, args.start, args.images, args.height)
    if args.slow_motion:
        steps = slow_plan(frames, args.slow_motion)
    else:
        steps = [(i, step) for i, step in enumerate(plan(frames))]
    print(f"{len(frames)} frames, {sum(s is not None for _, s in steps)} frames created", flush=True)
    rife = rt.motion_session(args.network)
    nets = gi.load(args.gmfss, args.device, 1.0)
    right_nets = gi.load(args.gmfss, args.device, 1.0, args.new_union) if args.new_union else None
    titles = ("GMFSS union", "GMFSS new union") if right_nets else ("RIFE", "GMFSS union")
    if args.slow_motion:
        titles = ("RIFE", "union in the middle + RIFE" if args.right == "melange" else "GMFSS union")
    if args.right == "ifnet_rife":
        right_nets = gi.rife_ifnet(gi.load(args.gmfss, args.device, 1.0), rife)
        titles = ("GMFSS union", "GMFSS union, IFNet = RIFE")
    pairs = {}
    w, h = 960, 540
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * w}x{h}",
                            "-r", "24000/1001", "-i", "-", "-vf",
                            f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{titles[0]}':"
                            "x=20:y=20:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.5,"
                            f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{titles[1]}':"
                            f"x={w + 20}:y=20:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.5",
                            "-c:v", "libx264", "-crf", "12", "-preset", "slow", "-pix_fmt", "yuv420p",
                            args.output + ".tmp.mp4"], stdin=subprocess.PIPE)
    for n, (i, step) in enumerate(steps):
        if step is None:
            left = right = frames[i]
        else:
            d, nxt, u = step
            a, b = frames[d], frames[nxt]
            key = (d, nxt)
            if key not in pairs:
                (pa, window), (pb, _) = gi.padded(a), gi.padded(b)
                pairs = {key: (gi.Gmfss(nets, pa, pb), gi.Gmfss(right_nets, pa, pb) if right_nets else None, window)}
            g, g_right, window = pairs[key]
            if args.slow_motion and args.right == "melange":
                mid = g.middle().cpu().numpy()[window]
                half = (a, mid, 2 * u) if u < 0.5 else (mid, b, 2 * u - 1)
                right = mid if u == 0.5 else gi.rife_at(*rife, *half)[0]
            else:
                right = g.at(u).cpu().numpy()[window]
            if g_right is not None:
                left, right = right, g_right.at(u).cpu().numpy()[window]
            else:
                left = gi.rife_at(*rife, a, b, u)[0]
        row = np.concatenate([rt.resize(np.clip(x, 0, 1), w, h, rt._area_axis) for x in (left, right)], 2)
        enc.stdin.write((row.transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8).tobytes())
        print(f"{n + 1}/{len(steps)}", flush=True)
    enc.stdin.close()
    enc.wait()
    if args.slow_motion:
        os.replace(args.output + ".tmp.mp4", args.output)
        print(args.output)
        return
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", args.output + ".tmp.mp4", "-filter_complex",
                    "[0:v]split[a][b];[b]setpts=2*PTS[s];[a][s]concat=n=2:v=1[v]", "-map", "[v]", "-c:v", "libx264",
                    "-crf", "12", "-preset", "slow", "-pix_fmt", "yuv420p", args.output], check=True)
    os.remove(args.output + ".tmp.mp4")
    print(args.output)


if __name__ == "__main__":
    main()
