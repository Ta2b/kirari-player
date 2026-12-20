#!/usr/bin/env python3
"""Summary of the small-card bench (tools/bench/light_bench.sh): per excerpt and per variant, the mean of the rounds.

  python3 -I tools/bench/light_bench_summary.py FOLDER
  python3 -I tools/bench/light_bench_summary.py --selftest

Columns: new frames per second according to Wayland if available, p95 interval measured on the player's side,
drops reported by the player, the network's GPU time per pass (Vulkan: "from the first timestamp to the last" of
--profile-dispatches; CUDA: the median of each stage of the .gpu.tsv), and the precision the log says it took for
SPAN (INT8 or not). Auto's verdict is read with the captures (capture-N-variant.ppm): a light variant only enters
Auto if it renders better than "econome" without losing frames.
"""
import glob
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_summary import read_stats, summarize, visible_stats  # noqa: E402

PASS = re.compile(r"excerpt(\d+)-round(\d+)-([a-z0-9-]+)\.tsv$")
VULKAN = re.compile(r"from the first timestamp to the last: ([0-9.]+) ms")
# The INT8 variant taken (src/app/play/live/chain_setup.cpp, usable_variant): its file and its measurements; a
# refusal writes its reason instead.
INT8 = re.compile(r"SPAN INT8: \S+-int8-[0-9a-f]{16}\.onnx \(")


def vulkan_ms(log_text):
    """The GPU time per pass of each network offloaded during the pass (medians of --profile-dispatches)."""
    return [float(v) for v in VULKAN.findall(log_text)]


def profile_ms(path):
    """{stage: median in ms} of the .gpu.tsv (the CUDA backend's GPU profile next to --stats), empty without it."""
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8") as handle:
        handle.readline()
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) == 5:
                out[fields[0]] = float(fields[3])
    return out


def read_text(path):
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as handle:
        return handle.read()


def collect(directory):
    """{(clip, variant): [run]}, each run a dict of measurements."""
    found = {}
    for path in sorted(glob.glob(os.path.join(directory, "excerpt*-round*-*.tsv"))):
        if path.endswith(".gpu.tsv"):
            continue
        match = PASS.search(os.path.basename(path))
        if not match:
            continue
        rows = read_stats(path)
        summary = summarize(rows, visible=visible_stats(path, rows))
        if not summary:
            continue
        base = path[:-len(".tsv")]
        log = read_text(base + ".kirari.log") + read_text(base + ".log")
        summary["vulkan_ms"] = vulkan_ms(log)
        summary["profile_ms"] = profile_ms(base + ".gpu.tsv")
        summary["int8"] = INT8.search(log) is not None
        found.setdefault((int(match[1]), match[3]), []).append(summary)
    return found


def mean(values):
    return statistics.fmean(values) if values else float("nan")


def report(found):
    lines = []
    for excerpt_ in sorted({key[0] for key in found}):
        lines.append(f"clip {excerpt_}")
        lines.append(f"  {'variant':14} {'rounds':>5} {'visible/s':>10} {'p95 ms':>8} {'dropped':>7} {'GPU ms':>8}  note")
        for (e, label), runs in sorted(found.items()):
            if e != excerpt_:
                continue
            gpu = [v for r in runs for v in r["vulkan_ms"]]
            stages = {}
            for r in runs:
                for name, ms in r["profile_ms"].items():
                    stages.setdefault(name, []).append(ms)
            notes = []
            if stages:
                notes.append("GPU profile: " + ", ".join(f"{n} {mean(v):.2f}" for n, v in sorted(stages.items())))
            if label == "span-int8":
                notes.append("INT8 taken" if all(r["int8"] for r in runs) else "INT8 not in the log: FP16?")
            visible = [r["visible"] for r in runs]
            rate = f"{mean([r['new_frames_s'] for r in visible]):.2f}" if all(visible) else "-"
            lines.append(f"  {label:14} {len(runs):5d} {rate:>10} "
                         f"{mean([r['p95_ms'] for r in runs]):8.2f} {mean([r['drops'] for r in runs]):7.1f} "
                         f"{f'{mean(gpu):.2f}' if gpu else '-':>8}  {' ; '.join(notes)}")
    return "\n".join(lines) if lines else "no readable run"


def selftest():
    import tempfile

    from bench_summary import COLUMNS

    def table(interval):
        rows = ["\t".join(COLUMNS)]
        for i in range(50):
            rows.append("\t".join(map(str, [i + 1, 1_000_000 + i * interval, i * interval, 1, 200, 900, 0, interval,
                                           0, "i", 0, 0, 0, 0])))
        return "\n".join(rows) + "\n"

    with tempfile.TemporaryDirectory() as tmp:
        for round_no in (1, 2):
            for label, ms in (("econome", None), ("artcnn-c4f16", 3.5), ("span-int8", None)):
                base = os.path.join(tmp, f"excerpt1-round{round_no}-{label}")
                with open(base + ".tsv", "w", encoding="utf-8") as f:
                    f.write(table(41_667))
                with open(base + ".kirari.log", "w", encoding="utf-8") as f:
                    if ms is not None:
                        f.write(f"total of the dispatches: 3.0 ms; from the first timestamp to the last: {ms} ms\n")
                if label == "span-int8":
                    with open(base + ".kirari.log", "w", encoding="utf-8") as f:
                        if round_no == 1:
                            f.write("SPAN INT8: 2x_b5f48-int8-0123456789abcdef.onnx (PSNR 45.1 dB)\n")
                        else:
                            f.write("SPAN INT8: refused, mean PSNR 30.2 dB\n")
                    with open(base + ".gpu.tsv", "w", encoding="utf-8") as f:
                        f.write("etape\tmesures\ttotal_ms\tmediane_ms\tp95_ms\nrole upscale\t10\t50.0\t5.0\t6.0\n")
        text = report(collect(tmp))
        assert "artcnn-c4f16" in text and " 3.50 " in text, text
        assert "GPU profile: role upscale 5.00" in text, text
        assert "INT8 not in the log" in text, text
        assert " 41.67 " in text, text  # 41.667 ms between two new frames
    print("OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    elif len(sys.argv) == 2:
        print(report(collect(sys.argv[1])))
    else:
        print(__doc__)
        sys.exit(2)
