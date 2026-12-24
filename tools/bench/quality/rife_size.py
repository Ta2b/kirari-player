#!/usr/bin/env python3
"""What RIFE estimated smaller than the image it warps costs the image, without a graphics card (ONNX Runtime).

  python3 -I tools/bench/quality/rife_size.py --video EXCERPT_1080P.mkv --network rife_v4.25.onnx [--json r.json]

The player estimated the motion at 720p with the retired "Motion precision" setting (motion_at_720p, removed for a
gain never measured: it now estimates at the working size); the retired per-pair scale estimated it at half that
size on pairs that move a lot. This bench measures these choices on a real
episode. For each window k, k+1, k+2 of a 1080p video where the three frames differ:

  - k and k+2 are reduced to height H (area mean, like the player's Area filter);
  - RIFE gives their flow and mask (the internal outputs of the shipped graph, before its own warp);
  - the flow is brought up bilinearly to 1080p, its values scaled, the mask too;
  - k and k+2 at 1080p are warped and blended like the warp stage (bilinear, edges repeated);
  - the output is compared with the real k+1, and with that of the 720p estimate (the retired setting).

The pair's motion (the 99.9th percentile of |flow| in pixels of the 720p estimate, like k_flow_max) says whether
it passes the per-pair scale threshold (single_run_motion: 15 px at 720p). "recompose" checks the bench: at full
size, the warp here against the whole graph's output (expected above 50 dB).

Needs python3 with numpy, onnx, onnxruntime, and ffmpeg. Background: docs/interpolation.md.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measures  # noqa: E402
import models  # noqa: E402
import sources  # noqa: E402

HEIGHT, WIDTH = 1080, 1920
REFERENCE = 720  # the retired 720p estimate
SINGLE_RUN_720 = 15.0  # kSingleRunMotion720


def motion_session(path):
    """The shipped graph, with the flow (input pixels) and the mask's logit as extra outputs, and the warp grid in
    FP32 (models.rife_feeds)."""
    import fp32
    import onnx
    import onnxruntime as ort

    model = fp32.split_grid(onnx.load(path))
    graph = model.graph
    mask = [n for n in graph.node if n.op_type == "Sigmoid"][-1].input[0]
    flow = [n for n in graph.node if n.op_type == "Reshape"][-1].input[0]
    for name in (flow, mask):
        graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT16, None))
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    return sess, [graph.output[0].name, flow, mask]


def _area_axis(n_in, n_out):
    """Weights of an axis' area mean (n_out ≤ n_in): the share of each input pixel under each output."""
    edges = np.arange(n_out + 1) * (n_in / n_out)
    w = np.zeros((n_out, n_in), np.float32)
    for o in range(n_out):
        lo, hi = edges[o], edges[o + 1]
        for i in range(int(np.floor(lo)), min(n_in, int(np.ceil(hi)))):
            w[o, i] = min(hi, i + 1) - max(lo, i)
    return w / w.sum(1, keepdims=True)


def _linear_axis(n_in, n_out):
    """Weights of an axis' bilinear filter, half-pixel centres, edges repeated."""
    center = (np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5
    lo = np.floor(center).astype(int)
    f = (center - lo).astype(np.float32)
    w = np.zeros((n_out, n_in), np.float32)
    rows = np.arange(n_out)
    np.add.at(w, (rows, np.clip(lo, 0, n_in - 1)), 1.0 - f)
    np.add.at(w, (rows, np.clip(lo + 1, 0, n_in - 1)), f)
    return w


def resize(img, width, height, axis):
    """img (C × H × W) to width × height, through separable weights (_area_axis or _linear_axis)."""
    _, h, w = img.shape
    return np.einsum("yh,chw,xw->cyx", axis(h, height), img, axis(w, width), optimize=True).astype(np.float32)


def warp(img, fx, fy):
    """Bilinear read of img at (x + fx, y + fy), edges repeated: RIFE's warp (align_corners grid)."""
    _, h, w = img.shape
    x = np.clip(np.arange(w, dtype=np.float32)[None, :] + fx, 0, w - 1)
    y = np.clip(np.arange(h, dtype=np.float32)[:, None] + fy, 0, h - 1)
    x0, y0 = np.minimum(np.floor(x).astype(int), w - 2), np.minimum(np.floor(y).astype(int), h - 2)
    ax, ay = x - x0, y - y0
    top = img[:, y0, x0] * (1 - ax) + img[:, y0, x0 + 1] * ax
    bottom = img[:, y0 + 1, x0] * (1 - ax) + img[:, y0 + 1, x0 + 1] * ax
    return top * (1 - ay) + bottom * ay


def estimate(sess, names, a, b, align):
    """The graph's output, the pair's flow (4 planes, pixels of a) and mask (after the sigmoid), in the window."""
    (pa, (top, left)), (pb, _) = models.pad(a, align), models.pad(b, align)
    x = models.rife_input(pa, pb, 0.5, 11)
    out, flow, mask = sess.run(names, models.rife_feeds(sess, x))
    _, h, w = a.shape
    window = (slice(None), slice(top, top + h), slice(left, left + w))
    mask = mask[0].astype(np.float32)[window]
    return (np.clip(out[0].astype(np.float32), 0, 1)[window], flow[0].astype(np.float32)[window],
            1.0 / (1.0 + np.exp(-mask)))


def blend(a, b, flow, mask):
    return np.clip(warp(a, flow[0], flow[1]) * mask + warp(b, flow[2], flow[3]) * (1.0 - mask), 0, 1)


def at_height(sess, names, a, b, height, align):
    """(whole graph output or None, middle frame rendered at 1080p, estimated flow)."""
    if height >= HEIGHT:
        out, flow, mask = estimate(sess, names, a, b, align)
        return out, blend(a, b, flow, mask), flow
    width = int(round(WIDTH * height / HEIGHT / 2)) * 2
    sa, sb = resize(a, width, height, _area_axis), resize(b, width, height, _area_axis)
    _, flow, mask = estimate(sess, names, sa, sb, align)
    up = resize(flow, WIDTH, HEIGHT, _linear_axis)
    up[0::2] *= WIDTH / width
    up[1::2] *= HEIGHT / height
    return None, blend(a, b, up, resize(mask, WIDTH, HEIGHT, _linear_axis)), flow


def worst_block(ref, test, n=64):
    """PSNR of the worst n × n block: where a defect would show."""
    _, h, w = ref.shape
    return min(measures.psnr(ref[:, y:y + n, x:x + n], test[:, y:y + n, x:x + n])
               for y in range(0, h - n + 1, n) for x in range(0, w - n + 1, n))


def decode(video, count):
    """The count first frames of the video, as RGB bytes (a floating image per window only)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", f"scale={WIDTH}:{HEIGHT}", "-frames:v",
                          str(count), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True)
    frames = np.frombuffer(raw.stdout, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)

    class Frames:
        def __len__(self):
            return len(frames)

        def __getitem__(self, k):
            if isinstance(k, slice):
                return [self[i] for i in range(*k.indices(len(frames)))]
            return frames[k].transpose(2, 0, 1).astype(np.float32) / 255.0

    return Frames()


def measure(sess, names, align, win, heights):
    a, truth, b = win[0], win[1], win[2]
    row, outs = {}, {}
    for height in heights:
        direct, out, flow = at_height(sess, names, a, b, height, align)
        outs[height] = out
        if direct is not None:
            row["recompose"] = measures.psnr(direct, out)
        if height == REFERENCE:
            row["motion_720"] = float(np.percentile(np.abs(flow).max(0), 99.9))
        row[f"truth_{height}"] = measures.psnr(truth, out)
        row[f"worst_block_{height}"] = worst_block(truth, out)
    for height in heights:
        if height != REFERENCE:
            row[f"vs_720_{height}"] = measures.psnr(outs[REFERENCE], outs[height])
    return row


def summary(rows, heights):
    lines = ["| Estimated at | Pairs | Truth (dB) | Difference to 720p: mean | worst | Worst block, mean difference |",
             "|---|---:|---:|---:|---:|---:|"]
    groups = (("all", rows), ("calm (< 15 px)", [r for r in rows if r["motion_720"] < SINGLE_RUN_720]),
              ("strong (≥ 15 px)", [r for r in rows if r["motion_720"] >= SINGLE_RUN_720]))
    for label, group in groups:
        if not group:
            continue
        for height in heights:
            delta = [r[f"truth_{height}"] - r[f"truth_{REFERENCE}"] for r in group]
            block = [r[f"worst_block_{height}"] - r[f"worst_block_{REFERENCE}"] for r in group]
            lines.append(f"| {height}p, {label} | {len(group)} | {np.mean([r[f'truth_{height}'] for r in group]):.2f} "
                         f"| {np.mean(delta):+.2f} | {min(delta):+.2f} | {np.mean(block):+.2f} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--video", required=True, help="a 1080p clip (24 fps)")
    p.add_argument("--network", action="append", required=True, help="a shipped RIFE (11 planes), several allowed")
    p.add_argument("--heights", default="1080,720,540,360")
    p.add_argument("--windows", type=int, default=30)
    p.add_argument("--images", type=int, default=740, help="frames read at the start of the clip")
    p.add_argument("--json")
    p.add_argument("--md")
    args = p.parse_args()
    heights = sorted({int(v) for v in args.heights.split(",")} | {REFERENCE}, reverse=True)
    wins = sources.windows(decode(args.video, args.images), args.windows)
    results, text = {}, ""
    for path in args.network:
        name = os.path.basename(path)
        sess, names = motion_session(path)
        align = models.RIFE_ALIGN
        rows = []
        for label, win in wins:
            rows.append({"case": label, **measure(sess, names, align, win, heights)})
            print(name, json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in rows[-1].items()}),
                  flush=True)
        results[name] = rows
        checks = [r["recompose"] for r in rows if "recompose" in r]
        text += f"\n## {name}\n\n{len(rows)} windows" + (f", recomposed {np.mean(checks):.1f} dB" if checks else "")
        text += "\n\n"
        text += summary(rows, heights)
    print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as out:
            json.dump(results, out, indent=1)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as out:
            out.write(text)


if __name__ == "__main__":
    main()
