#!/usr/bin/env python3
"""Emulation of native GMFlow (docs/cuda-kernels.md) against ONNX Runtime on the "pair" graph of GMFSS union.

The pair graph is exported (export_gmfss.py) twice at the test size: in pure FP32 (the ground truth) and in FP16 as
the player gives it to TensorRT (the current one). The test pairs are real anime images
(data/calibration/calibration.mkv) moved by a known motion (translation, zoom, rotation, an object crossing the
background). For each recipe of gmflow_native_network.py, GMFlow's flow (motion{k}_1, both directions) is compared
with the FP32 graph's: mean EPE, 99.9th percentile and worst pixel, and flow PSNR (peak = largest |flow| of the
ground truth). Then the middle image (t = 0.5, all the rest of GMFSS in FP32 PyTorch, only the flow changes)
against the one from the FP32 flow: image PSNR, the unit of the project's guards (docs/cuda-kernels.md).

    python -I tools/gmfss/gmflow_native_emulate.py ROUE/vsgmfss_fortuna --work FOLDER [--width 640 --height 384]

The FP8 scales (fp8-* recipes) are calibrated on three pairs that are not test pairs.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I: the script's folder is not on the path
import gmflow_native_network as R  # noqa: E402
from export_gmfss import export, prepare, run_onnx  # noqa: E402
from gmfss_graph import Fusion, Pair, load_gmfss, pair_axes, pair_names, splat_all  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
VIDEO = REPO / "data/calibration/calibration.mkv"

# (time in calibration.mkv, motion); a motion: (dx, dy, zoom, degrees, object) in pixels of the pair.
TESTS = [
    (69.0, "translation", (6, -3, 1.0, 0.0, False)),
    (69.0, "pan", (60, 0, 1.0, 0.0, False)),
    (39.0, "zoom", (24, 10, 1.03, 0.0, False)),
    (39.0, "object", (10, 5, 1.0, 0.0, True)),
    (99.0, "rotation", (0, 0, 0.97, 4.0, False)),
    (99.0, "strong", (40, -25, 1.0, 2.0, True)),
]
CALIBRATION = [
    (15.0, "c-zoom", (24, 10, 1.03, 0.0, False)),
    (51.0, "c-object", (10, 5, 1.0, 0.0, True)),
    (81.0, "c-strong", (40, -25, 1.0, 2.0, True)),
]
ORDER = ["fp32", "fp16", "fp16-acc16", "fp16-pv16", "fp8-gemm", "fp8-gemm-acc16", "fp8-all"]


def image(instant: float, w: int, h: int) -> torch.Tensor:
    """An image of the video at w × (useful h), RGB [0, 1], [1, 3, h, w]."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(instant), "-i", str(VIDEO), "-frames:v", "1", "-vf",
                          f"scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    a = np.frombuffer(out, np.uint8).reshape(h, w, 3).astype(np.float32) / 255
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).contiguous()


def moved(img: torch.Tensor, dx: float, dy: float, zoom: float, deg: float) -> torch.Tensor:
    """img seen after a camera motion (affine around the centre), edges copied."""
    _, _, h, w = img.shape
    a = math.radians(deg)
    m = torch.tensor([[math.cos(a) / zoom, -math.sin(a) / zoom, -2 * dx / w],
                      [math.sin(a) / zoom, math.cos(a) / zoom, -2 * dy / h]], dtype=torch.float32)
    g = F.affine_grid(m.unsqueeze(0), list(img.shape), align_corners=False)
    return F.grid_sample(img, g, mode="bicubic", padding_mode="border", align_corners=False).clamp(0, 1)


def pair(instant: float, motion_, w: int, h: int) -> torch.Tensor:
    """frames [1, 6, h, w]: the image and its neighbour, the useful height (16:9) padded by copying the edge like
    gmfss_frames; an object (a cut from another image) crosses the background if asked."""
    hu = w * 9 // 16
    img0 = image(instant, w, hu)
    dx, dy, zoom, deg, moving_object = motion_
    img1 = moved(img0, dx, dy, zoom, deg)
    if moving_object:
        other = image(instant + 3.0, w, hu)
        oh, ow = hu // 3, w // 4
        y0, x0 = hu // 3, w // 3
        img0[:, :, y0 : y0 + oh, x0 : x0 + ow] = other[:, :, :oh, :ow]
        img1[:, :, y0 + 18 : y0 + 18 + oh, x0 - 30 : x0 - 30 + ow] = other[:, :, :oh, :ow]
    frames = torch.cat([img0, img1], 1)
    return F.pad(frames, (0, 0, 0, h - hu), mode="replicate")


def graphs(packet: Path, work: Path, w: int, h: int, scale: float) -> tuple[Path, Path]:
    """The pure FP32 pair graph and the player's FP16 one, exported once into the work folder."""
    GMFSS = load_gmfss(packet)
    models = str(packet / "models")
    suffix = "" if scale == 1.0 else "_s05"
    p32, p16 = work / f"pair{suffix}_fp32.onnx", work / f"pair{suffix}_fp16.onnx"
    frames = pair(*TESTS[0][::2], w, h)
    if not p32.exists():
        g = GMFSS(models, "union", scale, False).eval()
        export(Pair(g), (frames,), p32, ["frames"], pair_names(), pair_axes())
    if not p16.exists():
        g = prepare(GMFSS(models, "union", scale, False).eval(), "fp16")
        export(Pair(g), (frames.half(),), p16, ["frames"], pair_names(), pair_axes())
    return p32, p16


def flows_onnx(file_path: Path, frames: torch.Tensor, dtype) -> torch.Tensor:
    """The pair's two flows (motion0_1, motion1_1: 0 -> 1 and 1 -> 0 at half size), in f32."""
    outputs = dict(zip(pair_names(), run_onnx(file_path, {"frames": frames.to(dtype)})))
    return torch.cat([torch.from_numpy(outputs[f"motion{k}_1"][:, :2]).float() for k in (0, 1)], 0)


def emulated_flows(frames: torch.Tensor, sd: dict, r: R.Recipe, scale: float) -> torch.Tensor:
    """The pair's flow by the recipe: GMFlow on the half images (and their half at half flow), brought back to half
    size like Pair (bilinear, / scale), rounded to FP16 like the graph's output."""
    half = F.interpolate(frames, scale_factor=0.5, mode="bilinear")
    if scale != 1.0:
        half = F.interpolate(half, scale_factor=scale, mode="bilinear")
    half = R.stored(half, r)
    flow = R.gmflow(half[:, :3], half[:, 3:], sd, r)
    if scale != 1.0:
        flow = F.interpolate(flow, scale_factor=1 / scale, mode="bilinear") / scale
    return R.stored(flow, r)


def gaps(flow: torch.Tensor, truth: torch.Tensor) -> dict:
    epe = (flow - truth).norm(dim=1).flatten()
    peak = max(float(truth.norm(dim=1).max()), 1.0)
    mse = float(((flow - truth) ** 2).mean())
    psnr = 10 * math.log10(peak**2 / mse) if mse > 0 else float("inf")
    return {"epe": float(epe.mean()), "p999": float(torch.quantile(epe, 0.999)), "worst": float(epe.max()),
            "psnr": psnr}


class GivenFlow(torch.nn.Module):
    """Replaces GMFlow in GMFSS: returns the given flow (both directions batched, at GMFlow's size)."""

    def __init__(self):
        super().__init__()
        self.flow = None

    def forward(self, *args, **kwargs):
        return self.flow


@torch.inference_mode()
def middle_image(gmfss, frames: torch.Tensor, flow_gmflow: torch.Tensor | None) -> torch.Tensor:
    """GMFSS's t = 0.5 image in FP32 PyTorch (splats of gmfss_graph), with this flow instead of GMFlow."""
    original = gmfss.flownet
    if flow_gmflow is not None:
        gmfss.flownet = GivenFlow()
        gmfss.flownet.flow = flow_gmflow
    try:
        outputs = Pair(gmfss)(frames)
    finally:
        gmfss.flownet = original
    half0, half1, warped = splat_all(outputs, 0.5)
    return Fusion(gmfss)(half0, half1, torch.tensor([[[[0.5]]]]), *warped)


def psnr_image(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float(((a - b) ** 2).mean())
    return 10 * math.log10(1 / mse) if mse > 0 else float("inf")


def flow_gmflow(frames: torch.Tensor, sd: dict, r: R.Recipe, scale: float) -> torch.Tensor:
    """The flow at GMFlow's size (what FlotDonne must return), in f32."""
    half = F.interpolate(frames, scale_factor=0.5, mode="bilinear")
    if scale != 1.0:
        half = F.interpolate(half, scale_factor=scale, mode="bilinear")
    half = R.stored(half, r)
    return R.stored(R.gmflow(half[:, :3], half[:, 3:], sd, r), r)


def calibrated(sd: dict, w: int, h: int, scale: float) -> dict:
    r = R.recipe("fp16")
    r.releve = {}
    for instant, _, motion_ in CALIBRATION:
        emulated_flows(pair(instant, motion_, w, h), sd, r, scale)
    return r.releve


def line(name: str, e: dict, img: float | None, extra: str = "") -> str:
    img_txt = f"{img:7.2f}" if img is not None else "      -"
    return (f"| {name:<16} | {e['epe']:.4f} | {e['p999']:.3f} | {e['worst']:.3f} | {e['psnr']:6.2f} | {img_txt} |"
            f"{extra}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("package", type=Path, help="vsgmfss_fortuna folder extracted from the wheel")
    parser.add_argument("--work", type=Path, required=True, help="folder of the exported graphs")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--scale", type=float, choices=(1.0, 0.5), default=1.0)
    parser.add_argument("--recipes", default=",".join(ORDER))
    parser.add_argument("--images", action="store_true", help="also the middle frame (longer)")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    packet = args.package.resolve()
    sd = torch.load(packet / "models/flownet.pkl", map_location="cpu")
    p32, p16 = graphs(packet, args.work, args.width, args.height, args.scale)
    scales = calibrated(sd, args.width, args.height, args.scale)
    recipes = args.recipes.split(",")
    GMFSS = load_gmfss(packet)
    gmfss = GMFSS(str(packet / "models"), "union", args.scale, False).eval() if args.images else None
    cumulative: dict[str, list] = {}
    print(f"GMFlow, pair {args.width}x{args.height}, scale {args.scale}; against ONNX Runtime FP32")
    for instant, name, motion_ in TESTS:
        frames = pair(instant, motion_, args.width, args.height)
        truth = flows_onnx(p32, frames, torch.float32)
        current = flows_onnx(p16, frames, torch.float16)
        ref_img = middle_image(gmfss, frames, None) if gmfss is not None else None
        amp = float(truth.norm(dim=1).max())
        print(f"\n{name} (t = {instant} s, |flow| max {amp:.1f} px at half size)")
        print("| recipe           | EPE    | p99.9 | worst | PSNR flow | PSNR frame |")
        lines = [("onnx-fp16", current, None)]
        for name_r in recipes:
            r = R.recipe(name_r, scales)
            t0 = time.time()
            g = flow_gmflow(frames, sd, r, args.scale)
            flow = F.interpolate(g, scale_factor=1 / args.scale, mode="bilinear") / args.scale if args.scale != 1.0 else g
            lines.append((name_r, R.stored(flow, r), g, r, time.time() - t0))
        for item in lines:
            name_r, flow = item[0], item[1]
            e = gaps(flow, truth)
            img = None
            if gmfss is not None and name_r != "onnx-fp16":
                img = psnr_image(middle_image(gmfss, frames, item[2]), ref_img)
            elif gmfss is not None and args.scale == 1.0:
                img = psnr_image(middle_image(gmfss, frames, flow), ref_img)
            extra = f" f16 overflows {item[3].overflows}" if len(item) > 3 and item[3].overflows else ""
            print(line(name_r, e, img, extra), flush=True)
            cumulative.setdefault(name_r, []).append((e, img))
    print("\nSummary (mean of the EPEs, worst of the p99.9s and of the PSNRs):")
    print("| recipe           | EPE mean | p99.9 worst | PSNR flow mean / worst | PSNR frame mean / worst |")
    for name_r, rows in cumulative.items():
        epe = sum(e["epe"] for e, _ in rows) / len(rows)
        p999 = max(e["p999"] for e, _ in rows)
        ps = [e["psnr"] for e, _ in rows]
        im = [i for _, i in rows if i is not None]
        im_txt = f"{sum(im) / len(im):6.2f} / {min(im):6.2f}" if im else "      -"
        print(f"| {name_r:<16} | {epe:.4f} | {p999:.3f} | {sum(ps) / len(ps):6.2f} / {min(ps):6.2f} | {im_txt} |")


if __name__ == "__main__":
    main()
