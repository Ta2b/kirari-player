#!/usr/bin/env python3
"""Summary of the A/B bench: reads the excerptN-roundT-V-*.tsv files written by `kirari play --stats` (14 columns)
and compares A and B per excerpt.

  python3 -I tools/bench/bench_summary.py FOLDER [PASS.tsv ...]
  python3 -I tools/bench/bench_summary.py --visible START END PASS.tsv [...]
  python3 -I tools/bench/bench_summary.py --selftest

The visible cadence comes from the Wayland compositor's timestamped feedback. The player's times are separate
diagnostics. START and END bound the PTS in seconds, END excluded.

A difference is established if |mean(B) - mean(A)| exceeds twice the largest range (max - min) of the two
variants, with at least MIN_ROUNDS passes on each side. Its sign and the direction of the measurement tell a gain
from a regression. With fewer passes, the difference stays "to be confirmed".
"""
import csv
import glob
import math
import os
import re
import statistics
import sys
from collections import Counter

COLUMNS = ["seq", "host_us", "pts_us", "fresh", "acquire_us", "render_us", "queue_wait_us", "interval_us",
           "dropped", "why", "missing", "lag_us", "uninterpolated", "display_gpu_us"]
# Columns of the presentation feedback, missing from older records.
MIN_ROUNDS = 5  # passes on each side before concluding to a gain
FEEDBACK = ["present_id", "feedback_id", "target_us", "visible_us", "vsync_k", "level"]
# Input latency, missing from older records.
INPUT = ["input_us"]
SCREEN_COLUMNS = ["seq", "presented_us", "refresh_ns", "msc", "flags"]
VISIBLE = ("new_frames_s", "visible_p95_ms", "visible_p99_ms")
RUN_NAME = re.compile(r"excerpt(\d+)-round(\d+)-([AB])-[^.]+\.tsv")


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100.0
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def read_stats(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        if header not in (COLUMNS, COLUMNS + FEEDBACK, COLUMNS + FEEDBACK + INPUT):
            raise ValueError(f"{path}: unexpected header ({len(header)} columns, {len(COLUMNS)} expected)")
        rejected = 0
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != len(header):
                rejected += 1
                continue
            rows.append(dict(zip(header, fields)))
    # A player stopped while writing leaves one truncated last line; more means a damaged run, whose means
    # would silently lose measurements.
    if rejected:
        print(f"{path}: {rejected} line(s) without the {len(header)} columns left out", file=sys.stderr)
    if rejected > 1:
        raise ValueError(f"{path}: {rejected} malformed lines, the run is damaged")
    return rows


def visible_stats(path, rows):
    """Links each submission to its own feedback, including feedback that arrived out of order."""
    path = os.fspath(path)
    sidecar = path.removesuffix(".tsv") + ".screen.tsv"
    if not os.path.isfile(sidecar):
        return None
    with open(sidecar, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != SCREEN_COLUMNS:
            raise ValueError(f"{sidecar}: unexpected presentation header")
        stamps = {int(row["seq"]): int(row["presented_us"]) for row in reader}
    # A (surface, time) pair has only one visible frame. If the time is shared, keep the most recent
    # submission. Zero returns are explicit drops, distinct from returns still missing.
    confirmed = {}
    discarded = unanswered = 0
    for row in sorted(rows, key=lambda row: int(row.get("present_id", 0))):
        seq = int(row.get("present_id", 0))
        if not seq:
            continue
        stamp = stamps.get(seq)
        if stamp is None:
            unanswered += 1
        elif stamp == 0:
            discarded += 1
        else:
            confirmed[stamp] = row
    fresh = sorted(stamp for stamp, row in confirmed.items() if row["fresh"] == "1")
    if len(fresh) < 2:
        return None
    intervals = [b - a for a, b in zip(fresh, fresh[1:])]
    return {
        "new_frames_s": (len(fresh) - 1) * 1e6 / (fresh[-1] - fresh[0]),
        "visible_p50_ms": percentile(intervals, 50) / 1000.0,
        "visible_p95_ms": percentile(intervals, 95) / 1000.0,
        "visible_p99_ms": percentile(intervals, 99) / 1000.0,
        "new_frames": len(fresh),
        "repetitions_confirmees": sum(
            row["fresh"] == "0" and fresh[0] <= stamp <= fresh[-1] for stamp, row in confirmed.items()
        ),
        "compositor_discards": discarded,
        "no_feedback": unanswered,
    }


def summarize(rows, *, visible=None):
    fresh = [r for r in rows if r["fresh"] == "1"]
    if len(rows) < 2:
        return None
    intervals = [int(r["interval_us"]) for r in fresh if int(r["interval_us"]) > 0]
    # Target − shown gap, on the presentations that came back with a target time.
    misses = [int(r["visible_us"]) - int(r["target_us"]) for r in rows
              if r.get("feedback_id", "0") != "0" and int(r.get("target_us", "0")) > 0]
    return {
        "sigma_vise_ms": (statistics.pstdev(misses) / 1000.0) if len(misses) > 1 else 0.0,
        "visible": visible,
        "p50_ms": percentile(intervals, 50) / 1000.0,
        "p95_ms": percentile(intervals, 95) / 1000.0,
        "p99_ms": percentile(intervals, 99) / 1000.0,
        "sigma_ms": (statistics.pstdev(intervals) / 1000.0) if len(intervals) > 1 else 0.0,
        # A skipped frame raises both counters: it counts once, as in the player (lost_frames, frame_stats.h).
        "drops": max(int(rows[-1]["dropped"]), int(rows[-1]["missing"])),
        "acquire_ms": statistics.fmean(int(r["acquire_us"]) for r in rows) / 1000.0,
        "render_ms": statistics.fmean(int(r["render_us"]) for r in rows) / 1000.0,
    }


def verdict(a_values, b_values, *, higher_is_better):
    delta = statistics.fmean(b_values) - statistics.fmean(a_values)
    noise = max(max(a_values) - min(a_values), max(b_values) - min(b_values))
    if abs(delta) <= 2 * noise:
        return "noise"
    if min(len(a_values), len(b_values)) < MIN_ROUNDS:
        return f"to confirm (< {MIN_ROUNDS} runs)"
    improved = delta > 0 if higher_is_better else delta < 0
    return "confirmed gain" if improved else "regression"


def read_runs(directory, paths=None):
    """Reads the playback passes; the .screen.tsv and .gpu.tsv records have other formats."""
    if paths is None:
        paths = sorted(glob.glob(os.path.join(directory, "excerpt*-round*-*.tsv")))
    runs = []
    for path in paths:
        match = RUN_NAME.fullmatch(os.path.basename(path))
        if not match:
            continue
        rows = read_stats(path)
        summary = summarize(rows, visible=visible_stats(path, rows))
        if summary is None:
            raise ValueError(f"{path}: incomplete run")
        excerpt_, round_no, label = match.groups()
        runs.append((int(excerpt_), int(round_no), label, summary))
    if not runs:
        raise ValueError(f"{directory}: no readable run")
    return runs


def compare(directory, paths=None):
    runs = read_runs(directory, paths)
    counts = Counter((excerpt_, round_no, label) for excerpt_, round_no, label, _ in runs)
    for excerpt_, round_no in sorted({(excerpt_, round_no) for excerpt_, round_no, _, _ in runs}):
        if counts[excerpt_, round_no, "A"] != counts[excerpt_, round_no, "B"]:
            raise ValueError(f"clip {excerpt_}, round {round_no}: A and B runs incomplete")
    found = {}
    for excerpt_, _, label, summary in runs:
        found.setdefault((excerpt_, label), []).append(summary)
    lines = []
    for excerpt_ in sorted({key[0] for key in found}):
        lines.append(f"clip {excerpt_}")
        a_runs, b_runs = found[excerpt_, "A"], found[excerpt_, "B"]
        a_visible, b_visible = ([r["visible"] for r in runs] for runs in (a_runs, b_runs))
        if all(a_visible) and all(b_visible):
            lines.append("  presentation confirmed by Wayland")
            for name in VISIBLE:
                lines.append(compare_values(name, [s[name] for s in a_visible], [s[name] for s in b_visible]))
        else:
            lines.append("  visible cadence unavailable for one or more runs")
        lines.append("  player diagnostics")
        for name in ("p50_ms", "p95_ms", "p99_ms", "sigma_ms", "drops", "acquire_ms", "render_ms", "sigma_vise_ms"):
            lines.append(compare_values(name, [s[name] for s in a_runs], [s[name] for s in b_runs]))
    return "\n".join(lines)


def compare_values(name, a, b):
    mean_a, mean_b = statistics.fmean(a), statistics.fmean(b)
    decision = verdict(a, b, higher_is_better=name == "new_frames_s")
    return (f"  {name:16} A {mean_a:9.2f}  B {mean_b:9.2f}  difference {mean_b - mean_a:+9.2f}  "
            f"(A min/max {min(a):.2f}/{max(a):.2f})  {decision}")


def visible_window(path, start, end):
    rows = [row for row in read_stats(path) if start <= int(row["pts_us"]) < end]
    stats = visible_stats(path, rows)
    if stats is None:
        return f"{path} — cadence visible indisponible"
    return (f"{path} — {stats['new_frames_s']:.3f} fps, {stats['new_frames']} new frames, "
            f"{stats['repetitions_confirmees']} repeats submitted and confirmed, "
            f"{stats['compositor_discards']} discarded, {stats['no_feedback']} without feedback, "
            f"intervals p50/p95 {stats['visible_p50_ms']:.3f}/{stats['visible_p95_ms']:.3f} ms")


def selftest():
    def table(offset, count):
        rows = ["\t".join(COLUMNS)]
        for i in range(count):
            host = 1_000_000 + i * 41_667
            rows.append("\t".join(map(str, [i + 1, host, i * 41_667, 1, 200, 900 + offset, 0,
                                           41_667 + (i % 3) * offset, 0, "i", 0, 0, 0, 0])))
        return "\n".join(rows) + "\n"

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        for round_no in range(1, MIN_ROUNDS + 1):
            for label, offset in (("A", 0), ("B", 500)):
                with open(os.path.join(tmp, f"excerpt1-round{round_no}-{label}-1.tsv"), "w", encoding="utf-8") as f:
                    f.write(table(offset, 100))
        with open(os.path.join(tmp, "excerpt1-round1-A-1.gpu.tsv"), "w", encoding="utf-8") as f:
            f.write("profile file\n")
        report = compare(tmp)
        assert "clip 1" in report and "p95_ms" in report, report
        assert "regression" in report and "confirmed gain" not in report, report
        # A noisy B is not a winner, and three passes are not enough to conclude.
        assert verdict([10.0] * 5, [11.0, 15.0, 7.0, 13.0, 9.0], higher_is_better=False) == "noise"
        assert verdict([10.0] * 3, [12.0] * 3, higher_is_better=False).startswith("to confirm")
        assert verdict([120.0] * 5, [90.0] * 5, higher_is_better=True) == "regression"
        assert verdict([12.0] * 5, [10.0] * 5, higher_is_better=False) == "confirmed gain"
        # A truncated last line is left out; more malformed lines refuse the run.
        damaged = os.path.join(tmp, "damaged.tsv")
        with open(damaged, "w", encoding="utf-8") as f:
            f.write(table(0, 10) + "1\t2\n")
        assert len(read_stats(damaged)) == 10
        with open(damaged, "w", encoding="utf-8") as f:
            f.write(table(0, 10) + "1\t2\n3\t4\n")
        try:
            read_stats(damaged)
        except ValueError:
            pass
        else:
            raise AssertionError("a run with two malformed lines is read")
        for paths in ([], [os.path.join(tmp, "excerpt1-round1-A-1.tsv")]):
            try:
                compare(tmp, paths)
            except ValueError:
                pass
            else:
                raise AssertionError("an empty or incomplete record must be refused")
        assert percentile([1, 2, 3, 4], 50) == 2.5
        bad = os.path.join(tmp, "bad.tsv")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("a\tb\n")
        try:
            read_stats(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("a two-column header must be refused")
    print("bench_summary: self-test passed")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) >= 5 and sys.argv[1] == "--visible":
        try:
            start, end = (round(float(arg) * 1e6) for arg in sys.argv[2:4])
            if end <= start:
                raise ValueError("the end of the window must follow its start")
            for path in sys.argv[4:]:
                print(visible_window(path, start, end))
        except (OSError, ValueError) as error:
            sys.exit(str(error))
    elif len(sys.argv) >= 2:
        try:
            print(compare(sys.argv[1], sys.argv[2:] or None))
        except (OSError, ValueError) as error:
            sys.exit(str(error))
    else:
        print(__doc__)
        sys.exit(2)
