#!/usr/bin/env python3
"""Vérifie la grille ×4 et relie chaque retour Wayland à sa soumission."""

import argparse
import csv
import json
import math
import re
import statistics
from decimal import Decimal
from pathlib import Path


def rows(path):
    with path.open(newline="") as handle:
        return [
            {key: int(value, 16 if key == "flags" else 10) for key, value in row.items()}
            for row in csv.DictReader(handle, delimiter="\t")
        ]


def grid(source):
    for index, (left, right) in enumerate(zip(source, source[1:]), start=1):
        yield (left, index, index, 0, 1)
        for quarter in (1, 2, 3):
            yield (left + (right - left) * quarter // 4, index, index + 1, quarter, 4)
    yield (source[-1], len(source), len(source), 0, 1)


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return {
        f"p{q}": ordered[math.ceil(q * len(ordered) / 100) - 1]
        for q in (50, 95, 99)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("ffprobe", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--span", choices=("ncnn", "slang"), default="ncnn")
    args = parser.parse_args()

    frames = json.loads(args.ffprobe.read_text())["frames"]
    source = [int(Decimal(frame["best_effort_timestamp_time"]) * 1_000_000) for frame in frames]
    assert len(source) >= 2 and all(a < b for a, b in zip(source, source[1:])), "PTS source non ordonnés"
    submitted = rows(args.result / "sequence.tsv")
    keys = ("pts_us", "left", "right", "t_num", "t_den")
    assert [tuple(row[k] for k in keys) for row in submitted] == list(grid(source)), "grille ×4 différente"

    by_id = {row["present_id"]: row for row in submitted}
    assert len(by_id) == len(submitted) and 0 not in by_id, "identifiants de soumission invalides"
    feedback = rows(args.result / "screen.tsv")
    assert len({row["seq"] for row in feedback}) == len(feedback), "retour Wayland répété"
    assert all(row["seq"] in by_id and row["presented_us"] >= 0 for row in feedback), "retour orphelin"
    display = [row for row in feedback if row["presented_us"] > 0]

    delta = [b["target_us"] - a["target_us"] for a, b in zip(submitted, submitted[1:])]
    assert all(d > 0 for d in delta), "échéances non ordonnées"
    assert len({row["target_us"] - row["pts_us"] for row in submitted}) == 1, "horloge de rejeu différente"
    period = statistics.median(delta)
    submit_late = [row["submit_us"] - row["target_us"] for row in submitted]
    visible_late = [row["presented_us"] - by_id[row["seq"]]["target_us"] for row in display]

    log = args.log.read_text()
    dispatches = re.findall(r"^\d+-(?:quarter|both|times) render_value=\d+ "
                            r"gpu_motion_readbacks=0 frame_readbacks=0 [^\n]*? "
                            r"explicit_submits=(\d+) implicit_submits=0"
                            r"(?: span_slang_submits=(\d+))?", log, re.MULTILINE)
    if args.span == "slang":
        expected = [(2, 2), (1, 0), (1, 0)] + [(2, 1), (1, 0), (1, 0)] * (len(source) - 2)
    else:
        expected = [(8, 0), (1, 0), (1, 0)] + [(5, 0), (1, 0), (1, 0)] * (len(source) - 2)
    counts = [(int(ncnn), int(slang or 0)) for ncnn, slang in dispatches]
    assert counts == expected, "les soumissions NCNN/Slang ou la réutilisation de SPAN diffèrent"
    print(json.dumps({
        "source_frames": len(source),
        "synthetic_frames": 3 * (len(source) - 1),
        "submitted": len(submitted),
        "confirmed": len(display),
        "unconfirmed": len(submitted) - len(display),
        "discarded": len(feedback) - len(display),
        "without_feedback": len(submitted) - len(feedback),
        "span_route": args.span,
        "ncnn_explicit_submits": sum(ncnn for ncnn, _ in counts),
        "span_slang_submits": sum(slang for _, slang in counts),
        "median_target_period_us": period,
        "submit_delay_us": distribution(submit_late),
        "visible_delay_us": distribution(visible_late),
        "submitted_at_least_one_period_late": sum(delay >= period for delay in submit_late),
        "confirmed_at_least_one_period_late": sum(delay >= period for delay in visible_late),
    }, indent=2))


if __name__ == "__main__":
    main()
