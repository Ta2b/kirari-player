#!/usr/bin/env python3
"""Summary of the GPU profile of an A/B bench (tools/bench/bench.sh): reads the excerptN-roundT-V-*.gpu.tsv files
`kirari play --stats` writes next to its records and gives, per stage ("RIFE · rife_v4.25", SPAN…), the median of
each pass, A then B, and the difference of B's medians against A's, judged like bench_summary.py (noise,
to confirm under five passes, confirmed gain or regression).

  python3 -I tools/bench/bench_gpu_summary.py FOLDER

Without --gmfss-lanes, all the stages share one queue: a stage's median is then its engine's own cost
(docs/engines.md, docs/interpolation.md). A stage's name carries the loaded model, so A and B do not have
the same name for RIFE: stages are grouped by family, the text before "·".
"""
import glob
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_summary import verdict  # noqa: E402  (the same noise rule and minimum of passes)

NAME = re.compile(r"excerpt(\d+)-round(\d+)-([AB])-\d+(?:-\d+)?\.gpu\.tsv$")  # bench.sh: -<epoch>-<index>


def read(path):
    """The stages of a .gpu.tsv: name -> median in ms."""
    out = {}
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        col = header.index("mediane_ms")
        for line in f:
            cells = line.rstrip("\n").split("\t")
            if len(cells) > col:
                out[cells[0]] = float(cells[col])
    return out


def family(name):
    return name.split("·")[0].strip()


def collect(folder):
    """{excerpt: {family: {"A": [(round, stage, median)], "B": [...]}}}"""
    runs = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.gpu.tsv"))):
        m = NAME.search(os.path.basename(path))
        if not m:
            continue  # warm-up
        clip, round_no, label = int(m.group(1)), int(m.group(2)), m.group(3)
        for stage, median in read(path).items():
            runs.setdefault(clip, {}).setdefault(family(stage), {"A": [], "B": []})[label].append(
                (round_no, stage, median))
    return runs


def report(runs):
    lines = []
    for clip in sorted(runs):
        for fam, sides in sorted(runs[clip].items()):
            a = [v for _, _, v in sides["A"]]
            b = [v for _, _, v in sides["B"]]
            if not a or not b:
                continue
            names = " / ".join(sorted({s for _, s, _ in sides["A"]} | {s for _, s, _ in sides["B"]}))
            ma, mb = statistics.median(a), statistics.median(b)
            lines.append(f"clip {clip} · {fam} ({names})")
            lines.append("  A: " + " ".join(f"{v:.2f}" for v in a) + f"  median {ma:.2f} ms")
            lines.append("  B: " + " ".join(f"{v:.2f}" for v in b) + f"  median {mb:.2f} ms")
            judged = verdict(a, b, higher_is_better=False)
            lines.append(f"  B against A: {(mb / ma - 1) * 100:+.1f} % ({judged})" if ma > 0 else "  A is zero")
    return "\n".join(lines)


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    text = report(collect(argv[1]))
    print(text or "no counted run .gpu.tsv in this folder")
    return 0 if text else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
