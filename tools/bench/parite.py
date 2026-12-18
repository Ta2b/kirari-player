#!/usr/bin/env python3
"""Windows against Linux parity: compares two banc.sh folders, one played on Linux, the other on Windows, on the
same PC (dual boot), with the same excerpts and the same options.

  python3 -I tools/bench/parite.py LINUX-FOLDER WINDOWS-FOLDER
  python3 -I tools/bench/parite.py --selftest

Thresholds: per excerpt, the 99th percentile of the time per frame on Windows does not exceed Linux's by more than
5 %, and Windows does not lose more frames; the median time, rendering and acquisition stay within 10 %. Exit 1 as
soon as a threshold is crossed, to block a release.
"""
import os
import statistics
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from banc_resume import read_runs  # noqa: E402

# (measurement, relative margin allowed for Windows; None: none beyond Linux's)
THRESHOLDS = [("p99_ms", 0.05), ("pertes", None), ("p50_ms", 0.10), ("render_ms", 0.10), ("acquire_ms", 0.10)]


def gather(directory):
    """Mean of each measurement per excerpt, over all rounds and both variants."""
    runs = read_runs(directory)
    found = {}
    for extrait, _, _, summary in runs:
        found.setdefault(extrait, []).append(summary)
    metrics = {extrait: {name: statistics.fmean(s[name] for s in samples) for name, _ in THRESHOLDS}
               for extrait, samples in found.items()}
    return metrics, Counter((extrait, tour, label) for extrait, tour, label, _ in runs)


def compare(linux_dir, windows_dir):
    try:
        linux, linux_runs = gather(linux_dir)
        windows, windows_runs = gather(windows_dir)
    except (OSError, ValueError) as error:
        return str(error), True
    lines, failed = [], False
    common = sorted(set(linux) & set(windows))
    if not common:
        return "aucun extrait commun aux deux dossiers", True
    for extrait, tour, label in sorted(set(linux_runs) | set(windows_runs)):
        if linux_runs[extrait, tour, label] != windows_runs[extrait, tour, label]:
            failed = True
            lines.append(f"extrait {extrait}, tour {tour}, variante {label} : passages différents selon le système")
    for extrait in common:
        lines.append(f"extrait {extrait}")
        for name, margin in THRESHOLDS:
            lin, win = linux[extrait][name], windows[extrait][name]
            limit = lin if margin is None else lin * (1 + margin)
            ok = win <= limit + 1e-9
            failed |= not ok
            lines.append(f"  {name:11} Linux {lin:9.2f}  Windows {win:9.2f}  limite {limit:9.2f}  "
                         f"{'ok' if ok else 'ÉCART'}")
    lines.append("parité tenue" if not failed else "parité NON tenue")
    return "\n".join(lines), failed


def selftest():
    import tempfile
    from banc_resume import COLUMNS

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
        assert not failed and "parité tenue" in report, report
        report, failed = compare(os.path.join(tmp, "linux"), os.path.join(tmp, "win-lent"))
        assert failed and "p99_ms" in report, report
        report, failed = compare(os.path.join(tmp, "linux"), os.path.join(tmp, "win-pertes"))
        assert failed and "ÉCART" in report, report
        _, failed = compare(os.path.join(tmp, "linux"), os.path.join(tmp, "vide"))
        assert failed
        write(os.path.join(tmp, "linux"), 0, 0, excerpt=2)
        report, failed = compare(os.path.join(tmp, "linux"), os.path.join(tmp, "win-ok"))
        assert failed and "extrait 2" in report, report
    print("parite : auto-test réussi")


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
