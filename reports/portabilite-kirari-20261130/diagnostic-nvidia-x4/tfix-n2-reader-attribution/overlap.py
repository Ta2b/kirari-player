"""Mesure les intervalles réels entre préparation confiance et mélange dans un export Nsight."""

import sqlite3
from bisect import bisect_left
from collections import defaultdict

from tfix_native.nsys_window_profile import anchor, split_window, summarize


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and merged[-1][1] >= start:
            a, b = merged[-1]
            merged[-1] = (a, max(b, end))
        else:
            merged.append((start, end))
    return merged


def measure_head(prepared, blend, head, other):
    start, end = prepared, blend
    occupied = union((max(start, a), min(end, b)) for a, b in head)
    gaps = []
    cursor = start
    for a, b in occupied:
        gaps.append((cursor, a))
        cursor = b
    gaps.append((cursor, end))
    busy_elsewhere = union((max(start, a), min(end, b)) for a, b in other)
    concurrent = sum(max(0, min(b, d) - max(a, c)) for a, b in gaps for c, d in busy_elsewhere)
    gaps_total = end - start - sum(b - a for a, b in occupied)
    return {"head_envelope_us": (end - start) / 1000,
            "gaps_us": gaps_total / 1000,
            "gaps_with_same_context_other_stream_kernel_us": concurrent / 1000}


def analyze_overlap(path, steady_start):
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""SELECT k.start,k.end,k.globalPid AS pid,k.deviceId AS device,
            k.contextId AS context,k.streamId AS stream,k.correlationId AS correlation,
            k.graphNodeId AS node,s.value AS name
          FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
          WHERE k.end >= ? ORDER BY k.start""", (steady_start,)).fetchall()
    groups, activity = defaultdict(list), defaultdict(list)
    for row in rows:
        context = row["pid"], row["device"], row["context"]
        activity[context].append(row)
        if row["node"] and row["correlation"] is not None:
            groups[context, row["correlation"]].append(row)
    ends = {context: max(r["end"] - r["start"] for r in records) for context, records in activity.items()}
    starts = {context: [r["start"] for r in records] for context, records in activity.items()}
    values = defaultdict(list)
    for (context, correlation), records in groups.items():
        if records[0]["start"] < steady_start or not any(anchor(row["name"]) for row in records):
            continue
        window = split_window(records)
        if window is None or not all(window.values()):
            continue
        prepared, blend = window["conf_prepare"][0]["end"], window["blend"][0]["start"]
        if not prepared < blend:
            continue
        head_streams = {row["stream"] for row in window["head"]}
        first = bisect_left(starts[context], prepared - ends[context])
        last = bisect_left(starts[context], blend)
        other = [(row["start"], row["end"]) for row in activity[context][first:last]
                 if row["stream"] not in head_streams and row["correlation"] != correlation]
        head = [(row["start"], row["end"]) for row in window["head"]]
        for key, value in measure_head(prepared, blend, head, other).items():
            values[key].append(value)
    if not values:
        raise ValueError("aucune fenêtre Nsight complète pour analyser le recouvrement")
    return {key: summarize(samples) for key, samples in values.items()}
