#!/usr/bin/env python3
"""Attribuer les nœuds d'une fenêtre TFix dans un export SQLite Nsight.

Le groupement utilise le correlationId du lancement CUDA Graph, pas le nom
générique du noyau TRT (partagé avec SPAN/RIFE). Les ancres TfixShape imposent
l'ordre exact ; les groupes incomplets sont comptés et exclus.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import statistics


ANCHORS = ("first_kernel", "glue_kernel", "glue_kernel", "conf_kernel", "blend_kernel", "half_out_kernel")
STAGES = ("first", "bloc0", "glue1", "bloc1", "glue2", "bloc2", "conf_prepare", "head", "blend", "half_out")


def anchor(name):
    if "TfixShape" not in name:
        return None
    return next((key for key in set(ANCHORS) if f"::{key}(" in name), None)


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (pos - lo)


def summarize(values):
    return {"count": len(values), "p50_us": statistics.median(values), "p95_us": percentile(values, .95),
            "p99_us": percentile(values, .99), "mean_us": statistics.fmean(values)}


def split_window(items):
    items = sorted(items, key=lambda row: (row["start"], row["end"], row["node"]))
    anchors = [(i, anchor(row["name"])) for i, row in enumerate(items) if anchor(row["name"])]
    if tuple(name for _, name in anchors) != ANCHORS:
        return None
    a, b, c, d, e, f = (i for i, _ in anchors)
    # Un lancement normal ne contient pas d'autre noyau avant la première
    # colle ou après la restitution plein format. Une trace partielle est rouge.
    if a != 0 or f != len(items) - 1 or e + 1 != f:
        return None
    return dict(zip(STAGES, (items[a:a+1], items[a+1:b], items[b:b+1], items[b+1:c], items[c:c+1],
                            items[c+1:d], items[d:d+1], items[d+1:e], items[e:e+1], items[f:f+1])))


def duration(row):
    return (row["end"] - row["start"]) / 1000


def is_reformat(name):
    normalized = name.lower()
    return any(key in normalized for key in ("reformat", "nhwctonchw", "nchwtonhwc", "copypacked"))


def analyze(database, include_startup=False):
    with sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""SELECT k.start,k.end,k.globalPid AS pid,k.deviceId AS device,
            k.contextId AS context,k.streamId AS stream,k.correlationId AS correlation,
            k.graphNodeId AS node,s.value AS name
          FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
          WHERE k.correlationId IS NOT NULL AND k.graphNodeId IS NOT NULL""").fetchall()
        # L'essai de variantes natives au chargement peut être déjà dans une
        # trace --delay=3. L'ancienne capture de trial n'est pas le lecteur.
        steady_start = db.execute("""SELECT min(n.start) FROM NVTX_EVENTS n
            LEFT JOIN StringIds s ON s.id=n.textId
            WHERE coalesce(n.text,s.value)='upscale.produce'""").fetchone()[0]
    if not include_startup and steady_start is None:
        raise ValueError("trace sans marque de production réelle upscale.produce")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["pid"], row["device"], row["context"], row["correlation"])].append(dict(row))
    stage_sums, stage_spans, stage_reformats, stage_nodes = (defaultdict(list) for _ in range(4))
    total_sums, total_spans, incomplete, startup_excluded, node_counts, streams = [], [], 0, 0, set(), set()
    for items in groups.values():
        if not any(anchor(row["name"]) for row in items):
            continue
        if not include_startup and min(row["start"] for row in items) < steady_start:
            startup_excluded += 1
            continue
        parts = split_window(items)
        if parts is None or not all(parts.values()):
            incomplete += 1
            continue
        total_sums.append(sum(duration(row) for row in items))
        total_spans.append((max(row["end"] for row in items) - min(row["start"] for row in items)) / 1000)
        node_counts.add(len(items))
        streams.add(len({row["stream"] for row in items}))
        for stage, part in parts.items():
            stage_sums[stage].append(sum(duration(row) for row in part))
            stage_spans[stage].append((max(row["end"] for row in part) - min(row["start"] for row in part)) / 1000)
            stage_reformats[stage].append(sum(duration(row) for row in part if is_reformat(row["name"])))
            for row in part:
                stage_nodes[(stage, row["name"])].append(duration(row))
    if not total_sums:
        raise ValueError("aucune fenêtre TFix avec toutes les ancres dans cette trace")
    return {"database": str(database), "windows_complete": len(total_sums), "windows_incomplete": incomplete,
            "startup_excluded": startup_excluded, "steady_start_ns": steady_start,
            "include_startup": include_startup,
            "node_counts": sorted(node_counts), "streams_per_window": sorted(streams),
            "kernel_sum": summarize(total_sums), "window_span": summarize(total_spans),
            "stages": {stage: {"kernel_sum": summarize(stage_sums[stage]), "span": summarize(stage_spans[stage]),
                               "reformat_named": summarize(stage_reformats[stage]),
                               "kernels": [{"name": name, **summarize(values)}
                                           for (group, name), values in sorted(stage_nodes.items()) if group == stage]}
                       for stage in STAGES},
            "scope": "diagnostic nodes GPU; kernel sum et span observés, pas temps ABBA"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-startup", action="store_true", help="inclure explicitement les trials de chargement")
    args = parser.parse_args()
    report = analyze(args.database, args.include_startup)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: report[key] for key in ("windows_complete", "windows_incomplete", "startup_excluded", "node_counts",
                                                    "streams_per_window", "window_span")}, indent=2))


if __name__ == "__main__":
    main()
