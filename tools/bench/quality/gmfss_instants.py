#!/usr/bin/env python3
"""GMFSS Fortuna Union against RIFE on real time points, and what each shortcut that would fit GMFSS into a "High"
level costs the image (PyTorch for GMFSS, ONNX Runtime for RIFE).

  python3 -I tools/bench/quality/gmfss_instants.py --video EXCERPT_1080P.mkv \\
      --gmfss roue/vsgmfss_fortuna --network rife_v4.25.onnx --json r.json --md r.md

The vsgmfss_fortuna 1.0.0 wheel (HolyWu, MIT; network and weights from 98mxr/GMFSS_Fortuna, MIT) is extracted
without installing it, as for tools/gmfss/export_gmfss.py:

  pip download --no-deps vsgmfss_fortuna==1.0.0 -d gmfss
  python -m zipfile -e gmfss/vsgmfss_fortuna-1.0.0-py3-none-any.whl gmfss/roue

Sequences of four all-different 1080p frames of one shot (k to k+3, rife_instants.quadruples): k and k+3 form the
pair, k+1 and k+2 are the truths at t = ⅓ and ⅔ (--gap N: k and k+N, truths at i/N, the motion of a
low-frame-rate source). Everything happens at the working size (720p by default, area reduction; padded to a
multiple of 128 as the player did). For each time point, the PSNR against the real frame and the worst 64 × 64
block of:

  rife       RIFE at the time point (flow and mask of the shipped graph, warp and blend of the player's stage);
  gmfss      GMFSS Union (the wheel's weights: the old union) at the time point: pair (once), six splats, IFNet
             and GridNet (one fusion per time point);
  splats     GMFSS without fusion: the two frames splatted at the time point, blended (what GridNet brings);
  middle     a single fusion per pair, at the middle M; time t is derived from it by GMFSS's flow: M is splatted
             by (t − ½) times the flow brought to the middle (each side's flow splatted at ½), blended with the
             pair's nearest frame splatted at t, each weighing the inverse of its distance in time;
  middle_rife  a single fusion at the middle M, then RIFE on the half pair (a, M) or (M, b): half of the
             motion, one RIFE pass per time point.

Cost per pair at ×N (N − 1 time points), in fusions F (≈ 10.5 ms on a 4070 Ti at 720p) and RIFE passes R
(≈ 2.2 ms): gmfss (N − 1)·F; middle F (even time points: the middle fusion serves); middle_rife F + (N − 2)·R.

Needs python3 with numpy, torch, onnx, onnxruntime, and ffmpeg; a CUDA card speeds up GMFSS (--device cuda).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "..", "gmfss"))
import measures  # noqa: E402
import models  # noqa: E402
import rife_size as rt  # noqa: E402
CUT = 0.12  # rife_instants.CUT: mean difference beyond which two frames belong to different shots

GMFSS_ALIGN = 128  # the pair's planes at 128, like the player before 0.10.0
METHODS = ("rife", "gmfss", "splats", "middle", "middle_rife")


# ---------------------------------------------------------------------------------------------------------------
# GMFSS (PyTorch)

# The files of a 98mxr archive (train_log/) under the wheel's names.
TRAIN_LOG_NAMES = {"flownet.pkl": "flownet.pkl", "metric.pkl": "metric_union.pkl", "feat.pkl": "feat_union.pkl",
                   "fusionnet.pkl": "fusionnet_union.pkl", "rife.pkl": "rife.pkl"}


def weights_dir(path):
    """The weights folder under the wheel's names: the wheel's models/ as is, or a 98mxr train_log/ (the "new
    union model") linked under these names in a temporary folder."""
    import tempfile

    if os.path.exists(os.path.join(path, "metric_union.pkl")):
        return path
    linked = tempfile.mkdtemp(prefix="gmfss_weights_")
    for theirs, ours in TRAIN_LOG_NAMES.items():
        os.symlink(os.path.abspath(os.path.join(path, theirs)), os.path.join(linked, ours))
    return linked


def load(package, device, scale, weights=None):
    import torch
    from gmfss_graph import Fusion, Pair, load_gmfss

    gmfss_class = load_gmfss(os.path.abspath(package))
    models = weights_dir(weights or os.path.join(os.path.abspath(package), "models"))
    net = gmfss_class(models, "union", scale, False).eval().to(device)
    return Pair(net).eval(), Fusion(net).eval(), torch.device(device)


def rife_ifnet(nets, rife):
    """The same union networks, the internal IFNet replaced by the bench's RIFE (--network), without retraining:
    GridNet receives RIFE's frame at time t, at the half size where union runs its IFNet."""
    import torch

    class Ifnet(torch.nn.Module):
        def forward(self, half0, half1, time):
            a, b = (x[0].float().cpu().numpy() for x in (half0, half1))
            image = rife_at(*rife, a, b, float(time.reshape(-1)[0]))[0]
            return torch.from_numpy(np.ascontiguousarray(image))[None].to(half0.device, half0.dtype)

    nets[1].gmfss.ifnet = Ifnet()
    return nets


def splat_sums(source, flow, metric):
    """soft_splat's softmax splatting, without the normalisation: (Σ source·e^m·w, Σ e^m·w), to blend several
    sources before dividing."""
    import torch

    scale = metric.float().exp()
    values = torch.cat([source.float() * scale, scale], 1)
    b, c, h, w = values.shape
    tx = torch.arange(w, dtype=torch.float32, device=flow.device).view(1, 1, w) + flow[:, 0].float()
    ty = torch.arange(h, dtype=torch.float32, device=flow.device).view(1, h, 1) + flow[:, 1].float()
    x0, y0 = torch.floor(tx), torch.floor(ty)
    out = torch.zeros(c, h * w, device=flow.device)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        cx, cy = x0 + dx, y0 + dy
        wx = tx - x0 if dx else x0 + 1 - tx
        wy = ty - y0 if dy else y0 + 1 - ty
        keep = ((cx >= 0) & (cx < w) & (cy >= 0) & (cy < h))[0].reshape(-1)
        index = (cy * w + cx).long()[0].reshape(-1)[keep]
        out.index_add_(1, index, (values[0].reshape(c, -1) * (wx * wy)[0].reshape(1, -1))[:, keep])
    out = out.view(1, c, h, w)
    return out[:, :-1], out[:, -1:]


class Gmfss:
    """A GMFSS Union pair: its "pair" outputs once, then fusions on demand."""

    def __init__(self, nets, a, b):
        import torch
        import torch.nn.functional as F

        self.pair, self.fusion, self.device = nets
        self.a = torch.from_numpy(a)[None].to(self.device)
        self.b = torch.from_numpy(b)[None].to(self.device)
        with torch.inference_mode():
            self.out = self.pair(torch.cat([self.a, self.b], 1))
        named = dict(zip(__import__("gmfss_graph").pair_names(), self.out))
        up = lambda x: F.interpolate(x.float(), scale_factor=2.0, mode="bilinear")  # noqa: E731
        m0, m1 = named["motion0_1"], named["motion1_1"]
        self.f01, self.f10 = up(m0[:, 0:2]) * 2.0, up(m1[:, 0:2]) * 2.0  # flows in pixels of the whole image
        self.z0, self.z1 = up(m0[:, 2:3]), up(m1[:, 2:3])
        self.fusions = 0
        self._middle = None

    def at(self, t):
        import torch
        from gmfss_graph import splat_all

        with torch.inference_mode():
            half0, half1, warped = splat_all(self.out, t)
            time_t = torch.full((1, 1, 1, 1), float(t), device=self.device)
            self.fusions += 1
            return self.fusion(half0, half1, time_t, *warped)[0].float()

    def middle(self):
        if self._middle is None:
            self._middle = self.at(0.5)
        return self._middle

    def side(self, t):
        """The pair's frame nearest to t splatted at t (sums), and its distance in time."""
        if t <= 0.5:
            return splat_sums(self.a, self.f01 * t, self.z0 * t), t
        return splat_sums(self.b, self.f10 * (1 - t), self.z1 * (1 - t)), 1 - t

    def splats(self, t):
        """GMFSS without GridNet: the two frames splatted at t, each weighing 1 − its distance."""
        (n0, d0), (n1, d1) = splat_sums(self.a, self.f01 * t, self.z0 * t), splat_sums(self.b, self.f10 * (1 - t),
                                                                                       self.z1 * (1 - t))
        w0, w1 = 1 - t, t
        return ((w0 * n0 + w1 * n1) / (w0 * d0 + w1 * d1 + 1e-7))[0]

    def from_middle(self, t):
        """Time t derived from the single middle fusion by GMFSS's flow (see the header)."""
        import torch

        if not hasattr(self, "_mid_flow"):
            # The displacement from the middle towards b, where each point is at the middle: ½·F01 splatted
            # from a, −½·F10 from b, blended by their weights; the middle's metric likewise, for the occlusion
            # order.
            na, da = splat_sums(torch.cat([0.5 * self.f01, 0.5 * self.z0], 1), 0.5 * self.f01, 0.5 * self.z0)
            nb, db = splat_sums(torch.cat([-0.5 * self.f10, 0.5 * self.z1], 1), 0.5 * self.f10, 0.5 * self.z1)
            mid = (na + nb) / (da + db + 1e-7)
            self._mid_flow, self._mid_z = mid[:, 0:2], mid[:, 2:3]
        s = (t - 0.5) / 0.5  # signed fraction of the half motion
        nm, dm = splat_sums(self.middle()[None], self._mid_flow * s, self._mid_z * abs(s))
        (nk, dk), dist = self.side(t)
        wm, wk = 1.0 / abs(t - 0.5), 1.0 / dist
        return ((wm * nm + wk * nk) / (wm * dm + wk * dk + 1e-7))[0].clamp(0, 1)


    def compose(self, t, fused, window, high_a, high_b):
        """The composition after SPAN of the player before 0.10.0 (gmfss_compose, kernels/spec/gmfss.h):
        out = H + up(F − L), H the blend of the upscaled sources splatted by the level-1 flow, L the same blend
        at the working size, F the fusion. Here the real 1080p frames play the upscaled sources (a perfect
        SPAN): the difference to the truth only comes from the composition."""
        import torch
        import torch.nn.functional as F

        crop = lambda x: x[:, :, window[1], window[2]]  # noqa: E731
        f01, f10, z0, z1 = crop(self.f01), crop(self.f10), crop(self.z0), crop(self.z1)
        low_a, low_b = crop(self.a), crop(self.b)
        factor = high_a.shape[1] // low_a.shape[2]
        hi = lambda x: F.interpolate(x, scale_factor=float(factor), mode="bilinear")  # noqa: E731

        def mix(a, b, f01, f10, z0, z1):
            parts = []
            for src, flow, z, s in ((a, f01, z0, t), (b, f10, z1, 1 - t)):
                n, d = splat_sums(src, flow * s, z * s)
                parts.append((n / (d + 1e-7), d / (d + 1e-7)))
            (p0, c0), (p1, c1) = parts
            w0, w1 = (1 - t) * c0, t * c1
            return (w0 * p0 + w1 * p1) / (w0 + w1 + 1e-7)

        th = lambda x: torch.from_numpy(x)[None].to(self.device)  # noqa: E731
        high = mix(th(high_a), th(high_b), hi(f01) * factor, hi(f10) * factor, hi(z0), hi(z1))
        low = mix(low_a, low_b, f01, f10, z0, z1)
        fused = torch.from_numpy(fused)[None].to(self.device)
        return (high + hi(fused - low)).clamp(0, 1)[0].cpu().numpy()


# ---------------------------------------------------------------------------------------------------------------
# RIFE (ONNX Runtime, like rife_instants.py but at the working size)

def rife_flow(sess, names, a, b, t):
    (pa, (top, left)), (pb, _) = models.pad(a, models.RIFE_ALIGN), models.pad(b, models.RIFE_ALIGN)
    x = models.rife_input(pa, pb, t, 11).astype(np.float16)
    _, flow, mask = sess.run(names, {sess.get_inputs()[0].name: x})
    _, h, w = a.shape
    window = (slice(None), slice(top, top + h), slice(left, left + w))
    flow = flow[0].astype(np.float32)[window]
    mask = 1.0 / (1.0 + np.exp(-mask[0].astype(np.float32)[window]))
    return rt.blend(a, b, flow, mask), flow, mask


def rife_at(sess, names, a, b, t):
    (pa, (top, left)), (pb, _) = models.pad(a, models.RIFE_ALIGN), models.pad(b, models.RIFE_ALIGN)
    x = models.rife_input(pa, pb, t, 11).astype(np.float16)
    _, flow, mask = sess.run(names, {sess.get_inputs()[0].name: x})
    _, h, w = a.shape
    window = (slice(None), slice(top, top + h), slice(left, left + w))
    flow = flow[0].astype(np.float32)[window]
    mask = 1.0 / (1.0 + np.exp(-mask[0].astype(np.float32)[window]))
    return rt.blend(a, b, flow, mask), float(np.percentile(np.abs(flow).max(0), 99.9))


# ---------------------------------------------------------------------------------------------------------------

def work(img, height):
    width = int(round(img.shape[2] * height / img.shape[1] / 2)) * 2
    return img if height == img.shape[1] else rt.resize(img, width, height, rt._area_axis)


def padded(img):
    p, (top, left) = models.pad(img, GMFSS_ALIGN)
    _, h, w = img.shape
    return p, (slice(None), slice(top, top + h), slice(left, left + w))


def save_png(path, img):
    import subprocess

    _, h, w = img.shape
    data = (np.clip(img, 0, 1).transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8).tobytes()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-",
                    path], input=data, check=True)


def perceptual(model, ref, out):
    """LPIPS (AlexNet): lower is closer to the truth to the eye; PSNR, on the other hand, prefers soft images."""
    import torch

    th = lambda x: torch.from_numpy(np.ascontiguousarray(x, np.float32))[None] * 2 - 1  # noqa: E731
    with torch.inference_mode():
        return float(model(th(ref), th(out)).item())


def sequences(frames, count, gap):
    """count sequences k..k+gap of all-different frames of one shot, spread over the excerpt (at gap = 3, the
    quadruples of rife_instants.py). A large gap imitates a low-frame-rate source: k and k+gap form the pair, the
    frames in between are the truths at i/gap."""
    from sources import differs

    cand = []
    for k in range(len(frames) - gap):
        win = frames[k:k + gap + 1]
        if all(differs(win[i], win[i + 1]) for i in range(gap)) and float(np.abs(win[0] - win[gap]).mean()) < CUT:
            cand.append(k)
    return [(k, frames[k:k + gap + 1]) for k in cand[::max(1, len(cand) // count)][:count]]


def instants(row):
    return range(1, row.get("gap", 3))


def measure(nets, rife, win, height, high=False, lpips_model=None, images=None, key=0, variants=()):
    import torch

    full = win
    win = [work(x, height) for x in win]
    n = len(win) - 1
    a, b = win[0], win[n]
    (pa, window), (pb, _) = padded(a), padded(b)
    started = time.perf_counter()
    g = Gmfss(nets, pa, pb)
    crop = lambda x: x.cpu().numpy()[window] if isinstance(x, torch.Tensor) else x  # noqa: E731
    others = [(name, Gmfss(n, pa, pb)) for name, n in variants]
    _, motion = rife_at(*rife, a, b, 0.5)
    row = {"motion": motion, "gap": n}
    for i in range(1, n):
        t = i / n
        mid = crop(g.middle())
        half = (a, mid, 2 * t) if t < 0.5 else (mid, b, 2 * t - 1)
        outs = {
            "rife": rife_at(*rife, a, b, t)[0],
            "gmfss": mid if t == 0.5 else crop(g.at(t)),
            "splats": crop(g.splats(t)),
            "middle": mid if t == 0.5 else crop(g.from_middle(t)),
            "middle_rife": mid if t == 0.5 else rife_at(*rife, *half)[0],
        }
        for name, other in others:
            outs[name] = crop(other.at(t))
        if images:
            save_png(os.path.join(images, f"{key:05d}_{i}_truth.png"), win[i])
        for name, out in outs.items():
            out = np.clip(out, 0, 1)
            row[f"{name}_{i}"] = measures.psnr(win[i], out)
            row[f"worst_block_{name}_{i}"] = rt.worst_block(win[i], out)
            if lpips_model is not None:
                row[f"lpips_{name}_{i}"] = perceptual(lpips_model, win[i], out)
            if images:
                save_png(os.path.join(images, f"{key:05d}_{i}_{name}.png"), out)
        if high:
            # At the output (2 × the working size): GMFSS upscaled bilinearly, the earlier composition, and
            # RIFE warping the 1080p frames with its upscaled flow (RIFE's warp after SPAN).
            factor = full[0].shape[1] / height  # 1080 / 720 = 1.5: the flow scales by the true ratio
            hw, hh = full[0].shape[2], full[0].shape[1]
            fused = outs["gmfss"]
            rife_out, rflow, rmask = rife_flow(*rife, a, b, t)
            up = rt.resize(rflow, hw, hh, rt._linear_axis) * factor
            outs_hi = {
                "hi_gmfss_bilinear": rt.resize(fused, hw, hh, rt._linear_axis),
                "hi_composed": g.compose(t, fused, window, full[0], full[n]),
                "hi_rife": rt.blend(full[0], full[n], up, rt.resize(rmask, hw, hh, rt._linear_axis)),
            }
            for name, out in outs_hi.items():
                out = np.clip(out, 0, 1)
                row[f"{name}_{i}"] = measures.psnr(full[i], out)
                row[f"worst_block_{name}_{i}"] = rt.worst_block(full[i], out)
    row["secondes"] = time.perf_counter() - started
    return row


def summary(rows, height):
    global METHODS
    METHODS = tuple(m for m in dict.fromkeys(METHODS + ("gmfss_half", "gmfss_new", "gmfss_ifnet_rife")) if f"{m}_1" in rows[0])
    gap = rows[0].get("gap", 3)
    count = sum(len(instants(r)) for r in rows)
    lines = [f"Working size {height}p, {len(rows)} pairs (k, k + {gap}), instants i/{gap}: {count} instants.",
             "", "| Motion (px at the working size) | Instants | " +
             " | ".join(f"{m} (dB)" for m in METHODS) + " | gmfss − rife | middle − gmfss | middle_rife − gmfss |",
             "|---|---:|" + "---:|" * (len(METHODS) + 3)]
    edges = (0, 15, 30, 45, 60, 90, 1e9)
    for lo, hi in list(zip(edges, edges[1:])) + [(0, 1e9)]:
        group = [r for r in rows if lo <= r["motion"] < hi]
        if not group:
            continue
        mean = {m: float(np.mean([r[f"{m}_{i}"] for r in group for i in instants(r)])) for m in METHODS}
        label = "all" if (lo, hi) == (0, 1e9) else (f"{lo} to {hi}" if hi < 1e9 else f"{lo} and more")
        lines.append(f"| {label} | {sum(len(instants(r)) for r in group)} | " + " | ".join(f"{mean[m]:.2f}" for m in METHODS) +
                     f" | {mean['gmfss'] - mean['rife']:+.2f} | {mean['middle'] - mean['gmfss']:+.2f} | "
                     f"{mean['middle_rife'] - mean['gmfss']:+.2f} |")
    if "lpips_gmfss_1" in rows[0]:
        lines += ["", "Mean LPIPS (lower: closer to the eye): " + ", ".join(
            f"{m} {np.mean([r[f'lpips_{m}_{i}'] for r in rows for i in instants(r)]):.4f}" for m in METHODS)]
    lines += ["", "Worst 64 × 64 block, mean (dB): " + ", ".join(
        f"{m} {np.mean([r[f'worst_block_{m}_{i}'] for r in rows for i in instants(r)]):.2f}" for m in METHODS)]
    worse = {m: min(r[f"{m}_{i}"] - r[f"gmfss_{i}"] for r in rows for i in instants(r)) for m in METHODS if m != "gmfss"}
    lines.append("Worst difference of an instant to GMFSS (dB): " + ", ".join(f"{m} {v:+.2f}" for m, v in worse.items()))
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--video", required=True, help="a 1080p clip (24 fps)")
    p.add_argument("--gmfss", required=True, help="the vsgmfss_fortuna folder extracted from the wheel")
    p.add_argument("--network", required=True, help="rife_v4.25.onnx (11 planes)")
    p.add_argument("--device", default="cpu", help="cpu or cuda (GMFSS)")
    p.add_argument("--scale", type=float, default=1.0,
                   help="GMFlow flow scale (1: GMFSS's; 0.5: the half flow of the earlier player)")
    p.add_argument("--height", type=int, default=720, help="working size")
    p.add_argument("--output", action="store_true",
                   help="also measures at 1080p (working size 540): GMFSS upscaled, the after-SPAN composition "
                        "from before 0.10.0, RIFE after SPAN")
    p.add_argument("--half", action="store_true", help="adds GMFSS at half flow (gmfss_half), the earlier player's")
    p.add_argument("--new-union", help="the train_log/ of 98mxr's \"new union model\" (gmfss_new)")
    p.add_argument("--lpips", action="store_true", help="adds LPIPS (pip install lpips)")
    p.add_argument("--ifnet-rife", action="store_true",
                   help="adds union with its IFNet replaced by the RIFE of --network, without retraining")
    p.add_argument("--images-dir", help="writes each instant of each method as PNG, and the truth")
    p.add_argument("--gap", type=int, default=3, help="frames between the pair (3: truths at ⅓ and ⅔)")
    p.add_argument("--sequences", type=int, default=40)
    p.add_argument("--images", type=int, default=740, help="frames read at the start of the clip")
    p.add_argument("--json")
    p.add_argument("--md")
    args = p.parse_args()
    import torch

    torch.set_grad_enabled(False)
    wins = sequences(rt.decode(args.video, args.images), args.sequences, args.gap)
    nets = load(args.gmfss, args.device, args.scale)
    variants = []
    if args.half:
        variants.append(("gmfss_half", load(args.gmfss, args.device, 0.5)))
    if args.new_union:
        variants.append(("gmfss_new", load(args.gmfss, args.device, args.scale, args.new_union)))
    if args.ifnet_rife:
        variants.append(("gmfss_ifnet_rife", rife_ifnet(load(args.gmfss, args.device, args.scale),
                                                       rt.motion_session(args.network))))
    lpips_model = None
    if args.lpips:
        import lpips

        lpips_model = lpips.LPIPS(net="alex", verbose=False).eval()
    if args.images_dir:
        os.makedirs(args.images_dir, exist_ok=True)
    rife = rt.motion_session(args.network)
    rows = []
    for k, win in wins:
        rows.append({"image": k, **measure(nets, rife, win, args.height, args.output, lpips_model, args.images_dir, k, variants)})
        print(json.dumps({key: round(v, 2) if isinstance(v, float) else v for key, v in rows[-1].items()}), flush=True)
    text = summary(rows, args.height)
    if args.output:
        hi = ("hi_gmfss_bilinear", "hi_composed", "hi_rife")
        text += "\nAt the 1080p output (real 1080p frames as upscaled sources), mean (dB): " + ", ".join(
            f"{m} {np.mean([r[f'{m}_{i}'] for r in rows for i in instants(r)]):.2f}" for m in hi)
        text += "; worst block: " + ", ".join(
            f"{m} {np.mean([r[f'worst_block_{m}_{i}'] for r in rows for i in instants(r)]):.2f}"
            for m in hi) + "\n"
    print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as out:
            json.dump(rows, out, indent=1)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as out:
            out.write(text)


if __name__ == "__main__":
    main()
