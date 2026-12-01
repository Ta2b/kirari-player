#!/usr/bin/env python3
"""Qualification HDR NVOF sur des images RIFE synthétiques, à PTS/fraction exacts.

Deux recettes distinctes : grade à l'écran sans SPAN, ou grade des sources SPAN
avant warp. On ne confond pas une preuve de lueur d'une source avec le masque
de la synthèse. Les deux images d'une paire sans lueur sont un négatif fort.
À exécuter seulement après accord, sous le verrou GPU et dans un profil isolé.
"""
import argparse
from bisect import bisect_right
from fractions import Fraction
import json
from pathlib import Path
import re

from lumieres_gpu import capture_records, compare, configuration, player_environment, run, source_pts


def classify_synthetic(row, pts, amplitudes):
    """Paire de sources vraie, non déduite du seul nombre de captures."""
    num, den = row["t_num"], row["t_den"]
    if not 0 < num < den or row["left"] == row["right"]:
        raise ValueError(f"instant synthétique non prouvé : {row}")
    position = row["pts_us"]
    right = bisect_right(pts, position)
    if right == 0 or right >= len(pts) or not pts[right - 1] < position < pts[right]:
        raise ValueError(f"PTS synthétique hors paire : {row}")
    left = right - 1
    fraction = Fraction(num, den)
    expected = pts[left] + fraction * (pts[right] - pts[left])
    # Tolérance du tick de la source MKV, conservateur pour une cadence fixe.
    if abs(expected - position) > 1000:
        raise ValueError(f"fraction incompatible avec les deux PTS sources : {row}")
    a, b = amplitudes[left], amplitudes[right]
    return {"source_left_index": left, "source_right_index": right,
            "source_left_pts_us": pts[left], "source_right_pts_us": pts[right],
            "amplitudes": [a, b], "both_quiet": a == 0 and b == 0,
            "fraction": [num, den], "center_index": left + float(fraction)}


def motion_gate(route, guided, control, comparisons, control_comparisons):
    """La preuve positive et la preuve négative sont toutes deux indispensables."""
    expected_scope = lambda row: (row["effect_where"] == "écran" if route == "screen" else
                                   (row["effect_where"] or "").startswith("grade avant le warp"))
    scope_ok = bool(guided) and all(expected_scope(row) for row in guided)
    control_scope = bool(control) and all(expected_scope(row) for row in control)
    control_mask = route != "screen" or all(row["sure_percent_rounded"] == 0 for row in control)
    control_render = len({row["pts_us"] for row in control_comparisons}) >= 5 and all(
        row["halo_roi"]["p95"] <= 0.2 and row["halo_roi"]["p99.9"] <= 1.0
        for row in control_comparisons)
    control_ok = control_scope and control_mask and control_render
    positive = any(not row["both_quiet"] and row["halo_roi"]["share_over_1"] >= 0.01
                   for row in comparisons)
    post = [row for row in comparisons if row["both_quiet"] and row["source_left_index"] >= 29]
    post_pts = len({row["pts_us"] for row in post})
    neutral_pq = bool(post) and all(row["halo_roi"]["p95"] <= 0.2 and row["halo_roi"]["p99.9"] <= 1.0
                                   for row in post)
    # Pour le grade écran, le journal correspond au masque de l'image réellement composée.
    # Pour le grade source, une synthèse mélange deux sources et le résumé de diagnostic
    # peut désigner une seule d'entre elles : la sortie PQ appariée seule sert de porte ici.
    screen_leaks = [row["pts_us"] for row in guided if route == "screen" and row["both_quiet"]
                    and row["sure_percent_rounded"] != 0]
    valid = scope_ok and control_ok and positive and post_pts >= 5 and neutral_pq and not screen_leaks
    return {"valid": valid, "expected_grade_scope": scope_ok, "control_neutral": control_ok,
            "control_render_neutral": control_render,
            "positive_render": positive, "post_extinction_distinct_pts": post_pts,
            "post_render_p95_le_0_2_p99_9_le_1": neutral_pq, "screen_mask_leaks_pts": screen_leaks,
            "prewarp_mask_summary_is_not_synthesis_oracle": route == "prewarp"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kirari", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--profile-from", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--route", choices=("screen", "prewarp"), required=True)
    p.add_argument("--factor", type=int, choices=(2, 7), default=2)
    p.add_argument("--motion", choices=("rife425", "rife422"), default="rife425")
    p.add_argument("--media-at", type=float, default=0.9)
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--allow-build", action="store_true", help="qualification qualité, pas un chrono")
    p.add_argument("--expect-clean", action="store_true")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    fixture = json.loads((args.fixture / "manifest.json").read_text())
    pts = source_pts(args.fixture / "pulse.mkv")
    amplitudes = fixture["scenarios"]["pulse"]["amplitude_codes"]
    if len(pts) != len(amplitudes):
        raise ValueError("fixture PTS/amplitudes divergents")
    env = player_environment(args.profile_from.resolve())
    env["SDL_VIDEODRIVER"] = "wayland"
    motion = "rife_v4.25.onnx" if args.motion == "rife425" else "rife_v4.22_lite.onnx"
    span = args.models / "onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
    captures = {}
    for tag, video, guided in (("base", "pulse", False), ("guided", "pulse", True),
                               ("control-base", "control", False), ("control", "control", True)):
        settings = out / f"reglages-{tag}"
        configuration(settings, "cuda")
        config = settings / "play.toml"
        value = config.read_text().replace("[grade]\nenabled = false", "[grade]\nenabled = true")
        if args.route == "prewarp":
            value = value.replace("[interpolation]\n", "[interpolation]\nspan_order = \"after\"\n")
        config.write_text(value)
        command = [str(args.kirari), "play", str((args.fixture / f"{video}.mkv").resolve()), "--debug", "--mute",
                   "--no-resume", "--window=640x360", "--present=wayland", "--seconds=3.8", "--work-height=1080",
                   f"--rife={args.factor}", "--motion=rife", f"--rife-model={args.models / 'rife' / motion}",
                   "--scene-map", f"--data-dir={settings}", f"--snapshot={out / (tag + '.pq.ppm')}",
                   f"--snapshot-media-at={args.media_at}", f"--snapshot-frames={args.count}",
                   "--snapshot-interpolated", "--snapshot-video-only"]
        if args.route == "screen":
            command.append("--no-upscale")
        else:
            command.append(f"--model={span}")
        if not args.allow_build:
            command.append("--trt-cache-only")
        if guided:
            command.append("--effect-highlights")
        (out / f"{tag}.command.json").write_text(json.dumps(command, indent=2))
        logfile = out / f"{tag}.log"
        run(command, logfile, args.timeout, env)
        log = logfile.read_text(errors="replace")
        if "instantané vidéo seule : sans interface ni incrustations" not in log:
            raise ValueError(f"{tag}: capture vidéo seule non confirmée")
        if ("HDR10 output (PQ BT.2020) · HDR · grade" not in log or "interpolation refusé" in log
                or "RIFE à la place" in log):
            raise ValueError(f"{tag}: recette HDR RIFE non confirmée")
        if guided and not re.search(r"(carte de la scène : \d+ paires lancées|carte de la scène : flux \(NVOFA\))", log):
            raise ValueError(f"{tag}: NVOF non confirmé")
        records = capture_records(log, source_only=False)
        captures[tag] = [{**row, **classify_synthetic(row, pts, amplitudes if video == "pulse" else [0] * len(pts))}
                         for row in records]
    def key(row):
        return row["pts_us"], row["t_num"], row["t_den"]
    def matched(first, second):
        base = {key(row): row for row in captures[first]}
        guided = {key(row): row for row in captures[second]}
        comparisons = []
        for k in sorted(base.keys() & guided.keys()):
            a, b = base[k], guided[k]
            if (a["source_left_pts_us"], a["source_right_pts_us"]) != (b["source_left_pts_us"], b["source_right_pts_us"]):
                raise ValueError("paire source divergente au même instant")
            comparisons.append({**b, **compare(out / a["file"], out / b["file"], b["center_index"], fixture)})
        return comparisons
    comparisons = matched("base", "guided")
    control_comparisons = matched("control-base", "control")
    result = {"route": args.route, "motion": args.motion, "factor": args.factor, "captures": captures,
              "comparisons": comparisons, "control_comparisons": control_comparisons,
              "gate": motion_gate(args.route, captures["guided"], captures["control"],
                                  comparisons, control_comparisons)}
    (out / "rapport.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"{args.route} ×{args.factor}, {len(comparisons)} PTS/fractions communs, porte {result['gate']['valid']}")
    return int(not comparisons or (args.expect_clean and not result["gate"]["valid"]))


if __name__ == "__main__":
    raise SystemExit(main())
