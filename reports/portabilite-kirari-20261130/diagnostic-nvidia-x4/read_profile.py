#!/usr/bin/env python3
"""Extrait les coûts hors moteurs et la couverture de la campagne ×4 ABBA."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics


STAGES = ("ingestion", "envoi de l'image décodée", "mesures de la paire", "entrée de RIFE",
          "relecture du ring", "écriture du ring", "warp et mélange", "source jusqu'à son SPAN")

SLOT = re.compile(r"anneau : (\d+) attentes d'un slot libre, ([\d.]+) ms en tout, la plus longue ([\d.]+) ms")
PAIR = re.compile(r"profil hôte · attente des mesures de la paire : médiane ([\d.]+) ms, "
                  r"p95 ([\d.]+) ms \((\d+)\)")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique_match(regex, content):
    matches = regex.findall(content)
    if len(matches) != 1:
        raise ValueError(f"{len(matches)} occurrences de {regex.pattern}")
    return matches[0]


def stages(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    selected = dict.fromkeys(STAGES)
    for row in rows:
        name = row["etape"]
        if name in STAGES or name.startswith("moteur "):
            if selected.get(name) is not None:
                raise ValueError(f"étape en double : {name}")
            selected[name] = {
                "count": int(row["mesures"]),
                "total_ms": float(row["total_ms"]),
                "p50_ms": float(row["mediane_ms"]),
                "p95_ms": float(row["p95_ms"]),
            }
    return selected


def display_stats(path, start, end):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream, delimiter="\t")
                if row["fresh"] == "1" and start <= int(row["pts_us"]) < end]
    samples = [int(row["display_gpu_us"]) for row in rows if int(row["display_gpu_us"]) > 0]
    return {
        "fresh_rows": len(rows),
        "display_gpu_known_samples": len(samples),
        "display_gpu_p50_us": statistics.median(samples) if samples else None,
        "render_host_p50_us": statistics.median(int(row["render_us"]) for row in rows),
    }


def collect(folder):
    summary_path = folder / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_order = [["nvidia", True], ["vulkan-rejeu", True], ["nvidia", False],
                      ["vulkan-rejeu", False], ["vulkan-rejeu", False], ["nvidia", False]]
    if not (summary["completed"] and summary["same_window"] and summary["show_fps"]
            and summary["factor"] == 4 and summary["order"] == expected_order
            and len(summary["rows"]) == len(expected_order)):
        raise ValueError("campagne ×4 ABBA complète et comparable attendue")
    runs = []
    for index, row in enumerate(summary["rows"], start=1):
        if row["warmup"]:
            continue
        role = row["role"]
        if [role, row["warmup"]] != expected_order[index - 1] or not row["completed"]:
            raise ValueError(f"passage {index} invalide")
        run = folder / f"{index}-{role}"
        tsv, log_path = run / "frames.gpu.tsv", run / "reader.log"
        log_sha256 = digest(log_path)
        if log_sha256 != row["log_sha256"]:
            raise ValueError(f"journal modifié : {log_path}")
        log = log_path.read_text(encoding="utf-8")
        slot_n, slot_total, slot_max = unique_match(SLOT, log)
        pair_p50, pair_p95, pair_n = unique_match(PAIR, log)
        coverage = row["requested_window_coverage"]
        frames = run / "frames.tsv"
        runs.append({
            "role": role, "run": run.name, "gpu_stage": stages(tsv),
            "gpu_tsv_sha256": digest(tsv), "log_sha256": log_sha256,
            "nvdec_surfaces_without_copy": "NVDEC : surfaces rendues sans copie" in log,
            "warp_direct_to_ring": "images intermédiaires écrites directement dans le slot du ring" in log,
            "host_slot_wait": {"count": int(slot_n), "total_ms": float(slot_total), "max_ms": float(slot_max)},
            "host_pair_wait": {"count": int(pair_n), "p50_ms": float(pair_p50), "p95_ms": float(pair_p95)},
            "grade_gpu": row["grade"],
            "rife_passes": row["settings_evidence"]["rife_passes"],
            "window_coverage": coverage,
            "display": display_stats(frames, coverage["start_pts_us"], coverage["end_pts_us_excluded"]),
            "frames_sha256": digest(frames),
        })
    return {"source_sha256": summary["source_sha256"], "summary_sha256": digest(summary_path), "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(collect(args.archive), ensure_ascii=False, indent=2, allow_nan=False))
