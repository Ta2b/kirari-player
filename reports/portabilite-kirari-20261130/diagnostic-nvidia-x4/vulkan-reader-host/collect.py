#!/usr/bin/env python3
"""Attribue les mesures hôte et Wayland des passages Vulkan déjà enregistrés."""

import argparse
import json
import re
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/bench"))
from banc_resume import percentile, visible_stats
from nvidia_ablation_e2e import SCREEN_COLUMNS, STATS_COLUMNS, strict_tsv


SHOW_COLUMNS = ("acquire_us", "render_us", "queue_wait_us")
TOML_COLUMNS = ("new_frames", "presents", "dropped", "missing", "uninterpolated", "playback_elapsed_us", "period_us")


def metrics(samples):
    result = {"count": len(samples), "negative_count": sum(value < 0 for value in samples)}
    if len(samples) > 1:
        result.update({f"p{p}_ms": percentile(samples, p) / 1000 for p in (50, 95, 99)})
        result["max_ms"] = max(samples) / 1000
    elif samples:
        result["sample_ms"] = samples[0] / 1000
    return result


def number(row, field):
    return int(row[field])


def start(row):
    return number(row, "host_us") - sum(number(row, field) for field in SHOW_COLUMNS)


def matched_wayland(rows, screen):
    stamps = {number(row, "seq"): number(row, "presented_us") for row in screen}
    if len(stamps) != len(screen) or any(seq <= 0 or stamp < 0 for seq, stamp in stamps.items()):
        raise ValueError("retours écran mal formés")
    ids = [number(row, "present_id") for row in rows if number(row, "present_id") > 0]
    if len(ids) != len(set(ids)):
        raise ValueError("identifiants de présentation dupliqués")
    # Même règle qu'au banc de cadence : le retour le plus récent représente une date partagée.
    visible_at = {}
    for row in sorted(rows, key=lambda row: number(row, "present_id")):
        stamp = stamps.get(number(row, "present_id"), 0)
        if stamp > 0:
            visible_at[stamp] = row
    return [(stamp, row) for stamp, row in sorted(visible_at.items()) if row["fresh"] == "1"], stamps


def show_cost(rows):
    result = {field.removesuffix("_us"): metrics([number(row, field) for row in rows]) for field in SHOW_COLUMNS}
    result["show_total_host"] = metrics([sum(number(row, field) for field in SHOW_COLUMNS) for row in rows])
    result["display_gpu_delayed"] = metrics([number(row, "display_gpu_us") for row in rows
                                               if number(row, "display_gpu_us") > 0])
    return result


def log_evidence(log):
    host_wait = re.findall(r"profil hôte · attente ([^\n]+?) : médiane ([0-9.]+) ms, p95 ([0-9.]+) ms \((\d+)\)", log)
    decoders = re.findall(r"piste (\d+) : (\S+) décodé par (\S+)", log)
    queues = re.findall(r"moteurs sur leur propre file \(famille (\d+), file (\d+)\)", log)
    loaded_models = re.findall(r"moteur Vulkan sur appareil partagé chargé · ([^\n]+)", log)
    waits = []
    for name, p50, p95, count in host_wait:
        count = int(count)
        values = {"p50_ms": float(p50), "p95_ms": float(p95)} if count > 1 else {"sample_ms": float(p50)}
        waits.append({"name": name, "count": count, **values})
    return {"decode_routes": [{"track": int(track), "codec": codec, "backend": backend}
                              for track, codec, backend in decoders],
            "separate_engine_queues": [{"family": int(family), "index": int(index)} for family, index in queues],
            "shared_models_loaded": loaded_models,
            "profiled_host_waits": waits}


def collect(folder):
    path = folder / "frames.tsv"
    rows = strict_tsv(path, STATS_COLUMNS)
    screen = strict_tsv(folder / "frames.screen.tsv", SCREEN_COLUMNS)
    report = tomllib.loads((folder / "reader.toml").read_text())
    log = (folder / "reader.log").read_text(errors="replace")
    if any(row["fresh"] not in ("0", "1") or row["level"] != "wayland" for row in rows):
        raise ValueError(f"{folder} : ce collecteur exige le niveau Wayland du passage de qualification")
    fresh = [row for row in rows if row["fresh"] == "1"]
    repeated = [row for row in rows if row["fresh"] == "0"]
    confirmed, stamps = matched_wayland(rows, screen)
    existing = visible_stats(path, rows, partial=True)
    if existing is None or existing["images_neuves"] != len(confirmed):
        raise ValueError(f"{folder} : désaccord sur les présentations confirmées avec le banc existant")
    fresh_ids = [number(row, "present_id") for row in fresh]
    post_swap = [stamp - number(row, "host_us") for stamp, row in confirmed]
    submit_visible = [stamp - (number(row, "host_us") - number(row, "queue_wait_us")) for stamp, row in confirmed]
    inter_show = [start(b) - number(a, "host_us") for a, b in zip(rows, rows[1:])]
    fresh_gaps = [start(b) - number(a, "host_us") for a, b in zip(rows, rows[1:]) if b["fresh"] == "1"]
    screen_numbers = {"abandoned_fresh": sum(stamps.get(pid) == 0 for pid in fresh_ids),
                      "unanswered_fresh": sum(pid not in stamps for pid in fresh_ids),
                      "positive_shared_stamp_superseded_fresh": sum(stamps.get(pid, 0) > 0 for pid in fresh_ids) - len(confirmed),
                      "coverage_fresh": len(confirmed) / len(fresh) if fresh else None}
    return {"run": str(folder), "backend": report["engine"], "gpu": report["gpu"],
            "reader_counters": {key: report[key] for key in TOML_COLUMNS if key in report},
            "recorded_rows": len(rows), "fresh_rows": len(fresh), "repeat_rows": len(repeated),
            "show_fresh": show_cost(fresh), "show_repeat": show_cost(repeated),
            "clock_lateness_fresh": metrics([number(row, "lag_us") for row in fresh]),
            "between_show_calls_all": metrics(inter_show), "between_show_calls_to_fresh": metrics(fresh_gaps),
            "wayland": {**existing, **screen_numbers, "submit_return_to_visible": metrics(submit_visible),
                        "swap_return_to_visible": metrics(post_swap),
                        "show_start_to_visible": metrics([stamp - start(row) for stamp, row in confirmed])},
            "log": log_evidence(log), "gpu_stages_existing": report.get("gpu_stage", [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps({"scope": "post-traitement CPU des relevés existants, durées non additives",
                         "runs": [collect(run) for run in args.runs]}, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
