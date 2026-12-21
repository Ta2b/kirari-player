#!/usr/bin/env python3
"""Quality bench of the player's networks against their FP32 reference, without a graphics card (ONNX Runtime).

  python3 -I tools/bench/quality/bench.py --models FOLDER [--video EPISODE.mkv] [--md report.md] [--json r.json]

FOLDER is tools/release/fetch-models.sh's (onnx/ and rife/). For each network, two questions:

  fidelity   does the shipped graph (FP16) give the image of its FP32 reference (fp32.py: same weights, all the
             computation in FP32)? PSNR, worst difference in 8-bit codes, 99.9th percentile, ΔE_ITP;
  truth      is the rendered image worth the real one? Interpolation: the middle frame, removed from the inputs
             (synthetic scenes of sources.py, or windows of an episode with --video). Upscaling: a 1080p shot
             halved then upscaled, compared with the shot, with bicubic as the baseline.

The thresholds of thresholds.json apply to the configuration they name (size, scenes, shots): the bench exits with
an error if a network does worse. --write-thresholds redoes them from the measurement, with a margin; it only
tightens them: a looser threshold also needs --loosen-thresholds, for a drop justified by its measurement and
written down. Another configuration (--video, --size…) is
a failure, except with --no-thresholds (nothing is then judged).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measures  # noqa: E402
import models  # noqa: E402
import report  # noqa: E402
import sources  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SPAN = ("2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
        "2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx",
        "2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
        "2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx",
        # ArtCNN, the light models of small cards: their image against SPAN's and bicubic's.
        "2x_ArtCNN_C4F32_rgb_fp16.onnx",
        "2x_ArtCNN_C4F16_rgb_fp16.onnx")
MOTION = ("rife_v4.25.onnx", "rife_v4.22_lite.onnx", "distil_drba_v2_lite.onnx")


def measure(path, cases, origin, provider):
    """A network on its cases (name, input, truth): the shipped one and its reference, frame by frame."""
    shipped = models.Network(path, provider=provider)
    ref = models.Network(origin, provider=provider) if origin else models.Network(path, True, provider)
    run = (lambda n, x: n.upscale(x)) if shipped.kind == "span" else (lambda n, x: n.middle(x))
    rows = []
    for name, given, truth in cases:
        out, out32 = run(shipped, given), run(ref, given)
        rows.append({"case": name, "fidelity": measures.compare(out32, out), "truth": measures.compare(truth, out),
                     "truth_fp32": measures.compare(truth, out32)})
        print(f"  {shipped.name[:44]:44s} {name:16s} fidelity {rows[-1]['fidelity']['psnr']:6.2f} dB  "
              f"truth {rows[-1]['truth']['psnr']:6.2f} dB", file=sys.stderr, flush=True)
    return {"model": shipped.name, "kind": shipped.kind, "reference": "original" if origin else "fp32 of the shipped graph",
            "ms": shipped.ms(), "ms_fp32": ref.ms(), "case": rows, **summary(rows)}


def summary(rows):
    def col(group, key):
        return [r[group][key] for r in rows]

    return {"fidelity_psnr": float(np.mean(col("fidelity", "psnr"))),
            "fidelity_psnr_worst": min(col("fidelity", "psnr")),
            "fidelity_gap_worst": max(col("fidelity", "gap_worst")),
            "fidelity_gap_p999": max(col("fidelity", "gap_p999")),
            "fidelity_itp_p999": max(col("fidelity", "itp_p999")),
            "truth_psnr": float(np.mean(col("truth", "psnr"))),
            "truth_psnr_worst": min(col("truth", "psnr")),
            "truth_ssim": float(np.mean(col("truth", "ssim"))),
            "truth_itp": float(np.mean(col("truth", "itp_mean"))),
            "truth_psnr_fp32": float(np.mean(col("truth_fp32", "psnr")))}


def baseline(cases):
    """The upscaling baseline: bicubic ×2, measured against the real image."""
    rows = [measures.compare(truth, np.clip(sources.bicubic2(given), 0.0, 1.0)) for _, given, truth in cases]
    return {"psnr": float(np.mean([r["psnr"] for r in rows])), "ssim": float(np.mean([r["ssim"] for r in rows])),
            "itp": float(np.mean([r["itp_mean"] for r in rows]))}


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", required=True, help="folder of fetch-models.sh (onnx/ and rife/)")
    p.add_argument("--calibration", default=os.path.join(ROOT, "data", "calibration", "calibration.mkv"))
    p.add_argument("--video", help="an episode: real motion replaces the synthetic scenes")
    p.add_argument("--size", default="1280x720", help="size of the interpolation frames")
    p.add_argument("--scenes", type=int, default=8, help="synthetic scenes, or windows of --video")
    p.add_argument("--shots", type=int, default=6, help="still shots upscaled by SPAN (18 at most)")
    p.add_argument("--images", type=int, default=2000, help="frames read at most from --video")
    p.add_argument("--only", choices=("span", "motion"), help="measure only one family")
    p.add_argument("--network", action="append", default=[], help="one more ONNX file (repeatable)")
    p.add_argument("--origin", action="append", default=[], metavar="NAME=FILE",
                   help="the original FP32 graph of a network, instead of the FP32 drawn from the shipped one")
    p.add_argument("--provider", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--thresholds", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "thresholds.json"))
    p.add_argument("--write-thresholds", action="store_true")
    p.add_argument("--loosen-thresholds", action="store_true",
                   help="with --write-thresholds: also loosen a threshold the measurement no longer meets")
    p.add_argument("--no-thresholds", action="store_true",
                   help="measure another configuration than the one of thresholds.json without failing (nothing is judged)")
    p.add_argument("--json")
    p.add_argument("--md")
    return p.parse_args(argv)


def build_cases(a, size):
    """The cases of each family: (name, input, truth)."""
    plans = sources.stills(a.calibration, 18)
    if not plans:
        raise SystemExit(f"{a.calibration}: no shot read")
    span = [(f"shot-{i + 1}", sources.halve(p), p) for i, p in enumerate(plans[:a.shots])]
    if a.video:
        wins = sources.windows(sources.frames(a.video, size, a.images), a.scenes)
        if not wins:
            raise SystemExit("no window of three different frames in the video")
    else:
        wins = sources.scenes(plans, size, a.scenes)
    return span, [(name, win, win[1]) for name, win in wins]


def main(argv=None):
    a = parse(argv)
    size = tuple(int(v) for v in a.size.split("x"))
    origins = dict(o.split("=", 1) for o in a.origin)
    span_cases, motion_cases = build_cases(a, size)
    config = {"size": a.size, "scenes": len(motion_cases), "shots": len(span_cases),
              "source": "video" if a.video else "synthetic"}
    paths = [] if a.only == "motion" else [os.path.join(a.models, "onnx", n) for n in SPAN]
    paths += [] if a.only == "span" else [os.path.join(a.models, "rife", n) for n in MOTION]
    paths += a.network
    results = []
    for path in paths:
        if not os.path.exists(path):
            raise SystemExit(f"{path}: missing (tools/release/fetch-models.sh downloads it)")
        kind = models.Network(path, provider=a.provider).kind
        cases = span_cases if kind == "span" else motion_cases
        results.append(measure(path, cases, origins.get(os.path.basename(path)), a.provider))
    doc = {"config": config, "bicubic": baseline(span_cases) if a.only != "motion" else None,
           "networks": results}
    print(report.table(doc))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(report.markdown(doc))
    if a.write_thresholds:
        looser = report.write_gates(a.thresholds, doc, a.loosen_thresholds)
        print(f"thresholds written: {a.thresholds}")
        for line in looser:
            print(("loosened: " if a.loosen_thresholds else "kept (--loosen-thresholds to loosen): ") + line)
        return 0
    failures = report.check_gates(a.thresholds, doc, a.no_thresholds)
    for line in failures:
        print(f"THRESHOLD: {line}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
