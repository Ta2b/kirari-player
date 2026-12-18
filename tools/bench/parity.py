#!/usr/bin/env python3
"""Windows against Linux parity: compares two bench.sh folders, one played on Linux, the other on Windows, on the
same PC (dual boot), with the same excerpts and the same options.

  python3 -I tools/bench/parity.py LINUX-FOLDER WINDOWS-FOLDER
  python3 -I tools/bench/parity.py --selftest

Thresholds: per excerpt, the 99th percentile of the time per frame on Windows does not exceed Linux's by more than
5 %, and Windows does not lose more frames; the median time, rendering and acquisition stay within 10 %. Exit 1 as
soon as a threshold is crossed, to block a release.
"""
import os
import statistics
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_summary import read_runs  # noqa: E402

# (measurement, relative margin allowed for Windows; None: none beyond Linux's)
THRESHOLDS = [("p99_ms", 0.05), ("pertes", None), ("p50_ms", 0.10), ("render_ms", 0.10), ("acquire_ms", 0.10)]


def gather(directory):
    """Mean of each measurement per excerpt, over all rounds and both variants."""
    runs = read_runs(directory)
    found = {}
    for excerpt_, _, _, summary in runs:
        found.setdefault(excerpt_, []).append(summary)
    metrics = {excerpt_: {name: statistics.fmean(s[name] for s in samples) for name, _ in THRESHOLDS}
               for excerpt_, samples in found.items()}
    return metrics, Counter((excerpt_, round_no, label) for excerpt_, round_no, label, _ in runs)


def compare(linux_dir, windows_dir):
    try:
        linux, linux_runs = gather(linux_dir)
        windows, windows_runs = gather(windows_dir)
    except (OSError, ValueError) as error:
        return str(error), True
    lines, failed = [], False
    common = sorted(set(linux) & set(windows))
    if not common:
        return "no clip common to both folders", True
    for excerpt_, round_no, label in sorted(set(linux_runs) | set(windows_runs)):
        if linux_runs[excerpt_, round_no, label] != windows_runs[excerpt_, round_no, label]:
            failed = True
            lines.append(f"clip {excerpt_}, round {round_no}, variant {label}: runs differ between the systems")
    for excerpt_ in common:
        lines.append(f"clip {excerpt_}")
        for name, margin in THRESHOLDS:
            lin, win = linux[excerpt_][name], windows[excerpt_][name]
            limit = lin if margin is None else lin * (1 + margin)
            ok = win <= limit + 1e-9
            failed |= not ok
            lines.append(f"  {name:11} Linux {lin:9.2f}  Windows {win:9.2f}  limit {limit:9.2f}  "
                         f"{'ok' if ok else 'GAP'}")
    lines.append("parity holds" if not failed else "parity does NOT hold")
    return "\n".join(lines), failed


def selftest():
    import tempfile
    from bench_summary import COLUMNS

    def write(directory, interval_extra, dropped, excerpt=1):
        rows = ["\t".join(COLUMNS)]
        for i in range(200):
            interval = 41_667 + (interval_extra if i >= 195 else 0)
            rows.append("\t".join(map(str, [i + 1, 1_000_000 + i * 41_667, i * 41_667, 1, 200, 900, 0, interval,
                                           dropped if i == 199 else 0, "i", 0, 0, 0, 0])))
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, f"extrait{excerpt}-tour1-A-1.tsv"), "w", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")

    with tempfile.TemporaryDirectory() as tmp:
        write(os.path.join(tmp, "linux"), 0, 0)
        write(os.path.join(tmp, "win-ok"), 0, 0)
        write(os.path.join(tmp, "win-lent"), 400_000, 0)
        write(os.path.join(tmp, "win-pertes"), 0, 3)
        report, failed = compare(os.path.join(tmp, "linux"), os.path.join(tmp, "win-ok"))
        assert not failed and "parity holds" in report, report
        report, failed = compare(os.path.join(tmp, "linux"), os.path.join(tmp, "win-lent"))
        assert failed and "p99_ms" in report, report
        report, failed = compare(os.path.join(tmp, "linux"), os.path.join(tmp, "win-pertes"))
        assert failed and "GAP" in report, report
        _, failed = compare(os.path.join(tmp, "linux"), os.path.join(tmp, "vide"))
        assert failed
        write(os.path.join(tmp, "linux"), 0, 0, excerpt=2)
        report, failed = compare(os.path.join(tmp, "linux"), os.path.join(tmp, "win-ok"))
        assert failed and "clip 2" in report, report
    print("parity: self-test passed")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) == 3:
        text, bad = compare(sys.argv[1], sys.argv[2])
        print(text)
        sys.exit(1 if bad else 0)
    else:
        print(__doc__)
        sys.exit(2)
