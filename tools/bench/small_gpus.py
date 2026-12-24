#!/usr/bin/env python3
"""Small-card bench (docs/anime4k.md): what Economy can upscale on an iGPU or a card without matrix units. It
decides kAnime4kInAuto and kLightSpanInAuto (src/chain/plan/auto_config.h).

Two measurements, on the machine to measure (shipped binary, not linux-prefix in Debug):

- Time: each variant plays the same excerpt fullscreen, without interpolation (--rife=0), twice in alternation
  (A, B, A, B…); the --stats record gives the dropped frames and the display's GPU time (Anime4K runs there), the
  GPU profile (.gpu.tsv) the engines' (SPAN, ArtCNN).
- Quality: a 1080p shot is scaled down to 540 lines by ffmpeg, which each variant exports, upscaled ×2; PSNR and
  SSIM against the original shot. Economy (without upscaling) serves as the baseline: its 540-line output is
  upscaled by ffmpeg (Lanczos), as the screen would do. The grade is off there: an HDR export is not comparable
  code for code with the SDR shot.

  python3 -I tools/bench/small_gpus.py --video EPISODE.mkv --output FOLDER \\
      [--start 300] [--seconds 30] [--rounds 2] [--kirari kirari] \\
      [--span FILE.onnx] [--artcnn FILE.onnx] [--model NAME=FILE.onnx]... [--option=--software-gpu]
  python3 -I tools/bench/small_gpus.py --selftest

Output: FOLDER/resume.md (the table to copy into the PR or docs/anime4k.md), FOLDER/resume.json, and one frame
from the middle of the shot per variant (FOLDER/quality/*.png) to judge by eye.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile

STATS_COLUMNS = 14  # tools/bench/bench_summary.py: COLUMNS
SPAN_PERFORMANCE = "2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"
ARTCNN = "2x_ArtCNN_C4F32_rgb_fp16.onnx"


def variants(args):
    """(name, player options): Economy first, the baseline; the others upscale from --height."""
    out = [("econome", ["--no-upscale"]),
           ("anime4k-fast", ["--model=anime4k-fast"]),
           ("anime4k-hq", ["--model=anime4k-hq"])]
    if args.span:
        out.append(("span-performance", [f"--model={args.span}"]))
    if args.artcnn:
        out.append(("artcnn", [f"--model={args.artcnn}"]))
    for extra in args.model:
        name, _, path = extra.partition("=")
        if not path:
            sys.exit(f"--model expects NAME=FILE: {extra}")
        out.append((name, [f"--model={path}"]))
    return out


def run(command, log=None):
    with open(log, "w", encoding="utf-8") if log else open(os.devnull, "w", encoding="utf-8") as sink:
        done = subprocess.run(command, stdout=sink, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              check=False)
    return done.returncode


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def read_stats(path):
    """Video frames shown, dropped (the larger of the cumulative dropped and missing counters of the last line,
    like bench_summary.py), and the display's GPU time (µs) of the new frames."""
    shown = 0
    last = None
    display = []
    with open(path, encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        at = {name: i for i, name in enumerate(header)}
        if len(header) < STATS_COLUMNS or "display_gpu_us" not in at:
            raise ValueError(f"{path}: unexpected header")
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != len(header):
                continue
            last = fields
            if fields[at["fresh"]] != "1":
                continue
            shown += 1
            if int(fields[at["display_gpu_us"]] or 0) > 0:
                display.append(int(fields[at["display_gpu_us"]]))
    lost = max(int(last[at["dropped"]]), int(last[at["missing"]])) if last else 0
    return shown, lost, display


def read_engines(path):
    """The sum of the medians of the networks' stages (ms per pass), from the GPU profile; 0 without a network. The
    profile also times the ingestion of the frame and the writing of the ring, which every variant pays."""
    if not os.path.exists(path):
        return 0.0
    total = 0.0
    with open(path, encoding="utf-8") as handle:
        handle.readline()
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 4 and "engine" in fields[0]:  # "engine 3×540×960", "native ArtCNN engine …"
                total += float(fields[3])
    return total


ANIME4K_LINE = re.compile(r"GPU profile · Anime4K: median ([0-9.]+) ms, p95 ([0-9.]+) ms")


def read_anime4k(log):
    """Median and p95 of the GPU time of Anime4K's passes (ms), read from the log; None without them."""
    if not os.path.exists(log):
        return None
    with open(log, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            found = ANIME4K_LINE.search(line)
            if found:
                return float(found.group(1)), float(found.group(2))
    return None


def schedule(plays, rounds):
    """The playback order: a round plays each variant once, then the next one (A, B, A, B…), so that a thermal
    or clock drift spreads over all variants instead of being confused with one of them."""
    return [(round_, name, options) for round_ in range(1, rounds + 1) for name, options in plays]


def timing(args, plays):
    rows = {name: [] for name, _ in plays}
    for round_, name, options in schedule(plays, args.rounds):
        # Economy plays the source as is; the others work at Economy's height.
        height = "--work-height=0" if name == "econome" else f"--work-height={args.height}"
        base = os.path.join(args.output, "time", f"{name}-{round_}")
        command = [args.kirari, "play", args.video, f"--start={args.start}", f"--seconds={args.seconds}",
                   "--fullscreen", "--mute", "--no-resume", "--rife=0",
                   f"--data-dir={os.path.join(args.output, 'data')}", f"--stats={base}.tsv", height,
                   *options, *args.option]
        code = run(command, f"{base}.log")
        if code != 0 or not os.path.exists(f"{base}.tsv"):
            print(f"failed: {name}, round {round_} (see {base}.log)", file=sys.stderr)
            continue
        shown, dropped, display = read_stats(f"{base}.tsv")
        rows[name].append({"images": shown, "perdues": dropped,
                           "display_ms": percentile(display, 50) / 1000.0,
                           "display_p95_ms": percentile(display, 95) / 1000.0,
                           "engines_ms": read_engines(f"{base}.gpu.tsv"),
                           "anime4k": read_anime4k(f"{base}.log")})
    return rows


def ffmpeg_scores(ffmpeg, candidate, reference, upscale=False):
    """Mean PSNR (dB) and SSIM of candidate against reference; upscale: candidate upscaled first (Lanczos)."""
    graph = "[0:v]scale=1920:1080:flags=lanczos[c];[c][1:v]" if upscale else "[0:v][1:v]"
    scores = {}
    for metric, pattern in (("psnr", r"average:([0-9.inf]+)"), ("ssim", r"All:([0-9.]+)")):
        done = subprocess.run([ffmpeg, "-hide_banner", "-nostats", "-i", candidate, "-i", reference,
                               "-lavfi", graph + metric, "-f", "null", "-"],
                              capture_output=True, text=True, check=False)
        found = re.findall(pattern, done.stderr)
        scores[metric] = float(found[-1]) if found else None
    return scores


def quality_data(output):
    """The player's settings folder for the exports: the grade off."""
    folder = os.path.join(output, "data-quality")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "play.toml"), "w", encoding="utf-8") as out:
        out.write("version = 2\n\n[colors]\ngrade = false\n")
    return folder


def video_facts(ffprobe, path):
    done = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=color_transfer,width,height", "-of", "json", path],
                          capture_output=True, text=True, check=False)
    streams = json.loads(done.stdout or "{}").get("streams", [])
    return streams[0] if streams else {}


def reference_filter(source):
    """The filter of the reference shot. An SDR one is labelled BT.709, like the player's SDR exports: without a
    label, the player would take its 540 lines for BT.601 and convert codes that ffmpeg compares as they are."""
    scale = "scale=1920:1080:flags=lanczos"
    if source.get("color_transfer") in ("smpte2084", "arib-std-b67"):
        return scale
    return f"{scale},setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"


def comparable(export, reference):
    """PSNR compares codes: they must mean the same light on both sides."""
    return export.get("color_transfer") == reference.get("color_transfer")


def quality(args, plays):
    folder = os.path.join(args.output, "quality")
    os.makedirs(folder, exist_ok=True)
    reference = os.path.join(folder, "reference.mkv")
    source = os.path.join(folder, "source-540.mkv")
    data = quality_data(args.output)
    # The original shot in 1080p, lossless: the ground truth.
    run([args.ffmpeg, "-y", "-ss", str(args.start), "-t", str(args.plan), "-i", args.video, "-an", "-sn",
         "-vf", reference_filter(video_facts(args.ffprobe, args.video)), "-c:v", "ffv1", "-pix_fmt", "yuv420p10le",
         reference])
    # What the variants start from. Scaled down here: without upscaling the player keeps the source's size.
    run([args.ffmpeg, "-y", "-i", reference, "-vf", "scale=960:540:flags=lanczos", "-c:v", "ffv1", "-pix_fmt",
         "yuv420p10le", source])
    expected = video_facts(args.ffprobe, reference)
    rows = {}
    for name, options in plays:
        out = os.path.join(folder, f"{name}.mkv")
        if os.path.exists(out):
            os.remove(out)
        command = [args.kirari, "play", source, "--mute", "--no-resume", "--rife=0", "--window=960x540",
                   f"--data-dir={data}", f"--keys=0.5:export-lossless={out}",
                   "--seconds=1", "--work-height=540", *options, *args.option]
        run(command, os.path.join(folder, f"{name}.log"))
        if not os.path.exists(out):
            print(f"export failed: {name} (see {folder}/{name}.log)", file=sys.stderr)
            continue
        got = video_facts(args.ffprobe, out)
        height = 540 if name == "econome" else 1080
        if not comparable(got, expected) or got.get("height") != height:
            print(f"export set aside: {name} is {got}, {height} lines in "
                  f"{expected.get('color_transfer')} expected", file=sys.stderr)
            continue
        rows[name] = ffmpeg_scores(args.ffmpeg, out, reference, upscale=name == "econome")
        run([args.ffmpeg, "-y", "-ss", str(args.plan / 2), "-i", out, "-frames:v", "1",
             os.path.join(folder, f"{name}.png")])
    return rows


def table(time_rows, quality_rows):
    lines = ["| Variant | Dropped frames | Display (ms, median / p95) | Engines (ms) | Anime4K (ms) "
             "| PSNR (dB) | SSIM |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name in dict.fromkeys([*time_rows, *quality_rows]):
        runs = time_rows.get(name, [])
        shown = sum(r["images"] for r in runs)
        dropped = sum(r["perdues"] for r in runs)
        total = shown + dropped
        lost = f"{dropped} of {total} ({100.0 * dropped / total:.1f} %)" if total else "—"
        display = (f"{statistics.median(r['display_ms'] for r in runs):.2f} / "
                   f"{max(r['display_p95_ms'] for r in runs):.2f}") if runs else "—"
        engines = f"{statistics.median(r['engines_ms'] for r in runs):.2f}" if runs else "—"
        a4k = [r["anime4k"] for r in runs if r["anime4k"]]
        a4k_text = f"{statistics.median(a[0] for a in a4k):.2f}" if a4k else "—"
        q = quality_rows.get(name, {})
        psnr = f"{q['psnr']:.2f}" if q.get("psnr") is not None else "—"
        ssim = f"{q['ssim']:.4f}" if q.get("ssim") is not None else "—"
        lines.append(f"| {name} | {lost} | {display} | {engines} | {a4k_text} | {psnr} | {ssim} |")
    return "\n".join(lines) + "\n"


def unanswered(args, time_rows, quality_rows):
    """The measurements asked for that no variant has."""
    out = []
    if not args.no_time and not any(time_rows.values()):
        out.append("time")
    if not args.no_quality and not any(row["psnr"] is not None for row in quality_rows.values()):
        out.append("quality")
    return out


def selftest():
    with tempfile.TemporaryDirectory() as folder:
        profile = os.path.join(folder, "run.gpu.tsv")
        with open(profile, "w", encoding="utf-8") as out:
            out.write("etape\tmesures\ttotal_ms\tmediane_ms\tp95_ms\n"
                      "ingestion\t9\t9\t1.5\t2\nring write\t9\t9\t2.5\t3\n"
                      "engine 3×540×960\t9\t9\t4.25\t5\n")
        assert read_engines(profile) == 4.25, "the frame's way in and out is not an engine"
        plain = quality_data(folder)
        with open(os.path.join(plain, "play.toml"), encoding="utf-8") as saved:
            assert "grade = false" in saved.read()
    pq = {"color_transfer": "smpte2084", "width": 1920}
    sdr = {"color_transfer": "bt709", "width": 1920}
    assert not comparable(pq, sdr)
    assert comparable(sdr, sdr)
    for untagged in ({}, {"color_transfer": "unknown"}, {"color_transfer": "smpte170m"}, sdr):
        assert reference_filter(untagged).endswith("color_trc=bt709:colorspace=bt709"), untagged
    assert "bt709" not in reference_filter(pq)
    asked = argparse.Namespace(no_time=False, no_quality=False)
    assert unanswered(asked, {"econome": []}, {}) == ["time", "quality"]
    assert unanswered(asked, {"econome": [{}]}, {"econome": {"psnr": None}}) == ["quality"]
    assert not unanswered(asked, {"econome": [], "artcnn": [{}]}, {"econome": {"psnr": 32.0}})
    assert not unanswered(argparse.Namespace(no_time=True, no_quality=True), {}, {})
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert ANIME4K_LINE.search("[app] GPU profile · Anime4K: median 3.21 ms, p95 4.50 ms (900 frames, …)")
    rows = {"econome": [{"images": 100, "perdues": 0, "display_ms": 1.0, "display_p95_ms": 2.0,
                         "engines_ms": 0.0, "anime4k": None}],
            "anime4k-fast": [{"images": 100, "perdues": 3, "display_ms": 4.0, "display_p95_ms": 6.0,
                              "engines_ms": 0.0, "anime4k": (3.0, 5.0)}]}
    text = table(rows, {"anime4k-fast": {"psnr": 38.5, "ssim": 0.98}})
    assert "| anime4k-fast | 3 of 103 (2.9 %) | 4.00 / 6.00 | 0.00 | 3.00 | 38.50 | 0.9800 |" in text, text
    assert "| econome | 0 of 100 (0.0 %)" in text, text
    order = [name for _, name, _ in schedule([("a", []), ("b", [])], 2)]
    assert order == ["a", "b", "a", "b"], order
    print("selftest: ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video")
    parser.add_argument("--output")
    parser.add_argument("--start", type=float, default=300.0, help="start of the clip, in seconds")
    parser.add_argument("--seconds", type=int, default=30, help="length of each timed playback")
    parser.add_argument("--plan", type=float, default=4.0, help="length of the shot exported for quality")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--height", type=int, default=540,
                        help="timed working height (Economy: half the screen, 540 at 1080p)")
    parser.add_argument("--kirari", default="kirari")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--span", help=f"SPAN Performance ({SPAN_PERFORMANCE})")
    parser.add_argument("--artcnn", help=f"ArtCNN ({ARTCNN})")
    parser.add_argument("--model", action="append", default=[], help="another model, NAME=FILE.onnx")
    parser.add_argument("--option", action="append", default=[],
                        help="extra option for each player launch (--software-gpu for a trial)")
    parser.add_argument("--no-time", action="store_true")
    parser.add_argument("--no-quality", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.video or not args.output:
        parser.error("--video and --output are required")
    os.makedirs(os.path.join(args.output, "time"), exist_ok=True)
    plays = variants(args)
    time_rows = {} if args.no_time else timing(args, plays)
    quality_rows = {} if args.no_quality else quality(args, plays)
    text = table(time_rows, quality_rows)
    with open(os.path.join(args.output, "resume.md"), "w", encoding="utf-8") as out:
        out.write(text)
    with open(os.path.join(args.output, "resume.json"), "w", encoding="utf-8") as out:
        json.dump({"time": time_rows, "quality": quality_rows}, out, indent=2, ensure_ascii=False)
    print(text)
    lost = unanswered(args, time_rows, quality_rows)
    if lost:
        sys.exit(f"no variant has a {' or a '.join(lost)} measurement: see the messages above")


if __name__ == "__main__":
    main()
