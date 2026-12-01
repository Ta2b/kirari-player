#!/usr/bin/env python3
"""Mesure réelle du guidage HDR NVOF : pulse, extinction, contrôle sans effet.

Le témoin A conserve les lueurs locales du grade et toute la recette, mais
pas le guidage par carte ; le témoin B ajoute seulement --effect-highlights.
Les captures PQ sont comparées aux PTS sources, jamais par numéro de fichier.
Exécuter sous le verrou GPU, dans un dossier de sortie neuf (idéalement /tmp).
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/bench/zml"))
sys.path.insert(0, str(ROOT / "tools/grade"))
from lecture import configuration, player_environment, run
from de_itp import delta_e, read_ppm16


PTS = re.compile(r"instantané (\S+\.pq\.ppm) : pts (\d+) us, paire (\d+)→(\d+), instant (\d+)/(\d+)")
EFFECT = re.compile(r"instantané (\S+\.pq\.ppm) \([^\n]+?\) : masque des effets \(([^\n]+?)\) ([^\n]+)")
SURE = re.compile(r"effet sûr sur (\d+) %")


def capture_records(log, source_only=True):
    effects = {}
    for filename, where, info in EFFECT.findall(log):
        match = SURE.search(info)
        effects[filename] = (where, int(match[1]) if match else (0 if "neutre" in info else None))
    records = []
    for filename, pts, left, right, num, den in PTS.findall(log):
        where, sure = effects.get(filename, (None, None))
        rec = {"file": filename, "pts_us": int(pts), "left": int(left), "right": int(right),
               "t_num": int(num), "t_den": int(den), "sure_percent_rounded": sure,
               "effect_where": where}
        if source_only and (rec["t_num"] != 0 or rec["t_den"] != 1):
            raise ValueError(f"source seule attendue : {rec}")
        records.append(rec)
    return records


def source_pts(video):
    got = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets", "-show_streams",
                          "-show_entries", "stream=time_base:packet=pts", "-of", "json", str(video)],
                         check=True, capture_output=True, text=True)
    data = json.loads(got.stdout)
    tick = Fraction(data["streams"][0]["time_base"])
    return [int(int(pkt["pts"]) * tick * 1_000_000) for pkt in data["packets"]]


def compare(a, b, index, manifest):
    first, second = read_ppm16(a), read_ppm16(b)
    if first.shape != second.shape:
        raise ValueError("taille de capture changée")
    height, width = first.shape[:2]
    cx, cy = manifest["halo_flow_center"]
    dx, dy = manifest["camera_flow_px"]
    sigma = manifest["halo_sigma"]
    yy, xx = np.ogrid[:height, :width]
    roi = (((xx * 960 / width - cx - index * dx) / sigma) ** 2
           + ((yy * 540 / height - cy - index * dy) / sigma) ** 2) <= 4
    de = delta_e(first, second)
    def stats(m):
        values = de[m]
        return {"p95": float(np.percentile(values, 95)), "p99": float(np.percentile(values, 99)),
                "p99.9": float(np.percentile(values, 99.9)),
                "max": float(np.max(values)), "share_over_1": float(np.mean(values > 1.0))}
    return {"halo_roi": stats(roi), "outside": stats(~roi)}


def extinction_gate(captures, comparisons, index, amplitudes, require_render_effect):
    """Porte de non-régression du guidage, distincte du simple rendu PQ.

    Une sortie identique à A ne prouve pas le correctif si le masque n'a jamais
    détecté la lueur. Inversement, un masque encore actif après extinction
    est un défaut même sur un décor trop sombre pour rendre sa fuite visible.
    """
    guide = {row["pts_us"]: row for row in captures["guided"] if row["pts_us"] in index}
    pulse = [row for pts, row in guide.items() if amplitudes[index[pts]] > 0]
    positive = any(row["sure_percent_rounded"] is not None and row["sure_percent_rounded"] > 0
                   for row in pulse)
    quiet = [row for pts, row in guide.items() if amplitudes[index[pts]] == 0]
    # Le premier zéro après les éclaircies est l'indice 29 (et 65 au second pulse).
    post = [row for row in quiet if index[row["pts_us"]] >= 29]
    leaks = [{"index": index[row["pts_us"]], "pts_us": row["pts_us"],
              "sure_percent": row["sure_percent_rounded"]}
             for row in quiet if row["sure_percent_rounded"] != 0]
    control_ok = bool(captures["control"]) and all(
        row["sure_percent_rounded"] == 0 for row in captures["control"])
    rendered = any(row["amplitude"] > 0 and row["halo_roi"]["share_over_1"] >= 0.01
                   for row in comparisons)
    post_render = [row for row in comparisons if row["source_index"] >= 29 and row["amplitude"] == 0]
    paired_post = len({row["source_index"] for row in post_render})
    # Le seuil p95 de 0,2 est déjà utilisé par le banc PQ historique. Il ne
    # remplace pas la neutralité exacte de la couche sûre dans les tests CPU.
    neutral_render = bool(post_render) and all(row["halo_roi"]["p95"] <= 0.2 for row in post_render)
    valid = (positive and len(post) >= 5 and paired_post >= 5 and not leaks and control_ok and neutral_render
             and (rendered or not require_render_effect))
    return {"valid": valid, "positive_mask": positive, "positive_render": rendered,
            "post_extinction_distinct_pts": len(post), "post_extinction_paired_pts": paired_post,
            "masked_quiet_frames": leaks,
            "control_neutral": control_ok, "post_render_p95_le_0_2": neutral_render,
            "require_render_effect": require_render_effect}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kirari", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--profile-from", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--media-at", type=float, default=0.9)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--expect-clean", action="store_true", help="exiger la porte d'extinction après correctif")
    p.add_argument("--require-render-effect", action="store_true",
                   help="témoin lumineux : exiger que le guidage change vraiment des pixels pendant la lueur")
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    fixture = json.loads((args.fixture / "manifest.json").read_text())
    pulse_pts = source_pts(args.fixture / "pulse.mkv")
    amplitudes = fixture["scenarios"]["pulse"]["amplitude_codes"]
    if len(pulse_pts) != len(amplitudes):
        raise ValueError("fixture PTS/amplitudes divergents")
    env = player_environment(args.profile_from.resolve())
    env["SDL_VIDEODRIVER"] = "wayland"
    captures = {}
    for tag, video, guided in (("base", "pulse", False), ("guided", "pulse", True), ("control", "control", True)):
        settings = args.out / f"reglages-{tag}"
        configuration(settings, "cuda")
        config = settings / "play.toml"
        config.write_text(config.read_text().replace("[grade]\nenabled = false", "[grade]\nenabled = true"))
        command = [str(args.kirari), "play", str((args.fixture / f"{video}.mkv").resolve()), "--debug", "--mute",
                   "--no-resume", "--window=640x360", "--present=wayland", "--seconds=3.8", "--work-height=1080",
                   "--no-upscale", "--rife=0", "--scene-map", "--trt-cache-only", f"--data-dir={settings}",
                   f"--snapshot={args.out / (tag + '.pq.ppm')}", f"--snapshot-media-at={args.media_at}",
                   f"--snapshot-frames={args.count}", "--snapshot-video-only"]
        if guided:
            command.append("--effect-highlights")
        (args.out / f"{tag}.command.json").write_text(json.dumps(command, indent=2))
        logfile = args.out / f"{tag}.log"
        run(command, logfile, args.timeout, env)
        log = logfile.read_text(errors="replace")
        if "instantané vidéo seule : sans interface ni incrustations" not in log:
            raise ValueError(f"{tag}: capture vidéo seule non confirmée")
        if "HDR10 output (PQ BT.2020) · HDR · grade" not in log:
            raise ValueError(f"{tag}: sortie HDR gradée non confirmée")
        if guided and not re.search(r"(carte de la scène : \d+ paires lancées|carte de la scène : flux \(NVOFA\))", log):
            raise ValueError(f"{tag}: NVOF non confirmé")
        captures[tag] = capture_records(log)
    base = {r["pts_us"]: r for r in captures["base"]}
    guided = {r["pts_us"]: r for r in captures["guided"]}
    index = {pts: i for i, pts in enumerate(pulse_pts)}
    comparisons = []
    for pts in sorted(base.keys() & guided.keys() & index.keys()):
        i = index[pts]
        comparisons.append({"pts_us": pts, "source_index": i, "amplitude": amplitudes[i],
                            "guided_sure_percent": guided[pts]["sure_percent_rounded"],
                            **compare(args.out / base[pts]["file"], args.out / guided[pts]["file"], i, fixture)})
    output = {"captures": captures, "comparisons": comparisons,
              "pulse_detected": any(r["sure_percent_rounded"] and amplitudes[index[r["pts_us"]]] > 0
                                    for r in captures["guided"] if r["pts_us"] in index),
              "no_effect_control": all(r["sure_percent_rounded"] in (0, None) for r in captures["control"])}
    output["extinction_gate"] = extinction_gate(captures, comparisons, index, amplitudes,
                                               args.require_render_effect)
    (args.out / "rapport.json").write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"PTS communs : {len(comparisons)} ; pulse détecté : {output['pulse_detected']} ; contrôle : {output['no_effect_control']}")
    return int(not comparisons or (args.expect_clean and not output["extinction_gate"]["valid"]))


if __name__ == "__main__":
    raise SystemExit(main())
