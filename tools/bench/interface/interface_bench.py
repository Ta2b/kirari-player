#!/usr/bin/env python3
"""Interface bench: the player's responsiveness while the chain runs.

Each scenario is a run of 20 s at most, driven by --keys, measured by --stats. The same scenario replayed on two
binaries or two settings is compared line by line.

  python3 -I tools/bench/interface/interface_bench.py --kirari=PATH --video=EPISODE.mkv --output=FOLDER
      [--start=SECONDS] [--rounds=3] [--scenarios=idle,bar,...] [-- PLAYER OPTIONS]
  python3 -I tools/bench/interface/interface_bench.py --resume FOLDER
  python3 -I tools/bench/interface/interface_bench.py --selftest

The scenarios:
  idle        playback without touching anything: the baseline of the cost per frame;
  bar         the mouse moves over the bar every 250 ms: the cost of the visible interface;
  menu        the settings menu opened, browsed with the wheel, closed;
  seek        five forward seeks (right arrow): from the key to the arrival frame;
  resize      the window resized every 500 ms;
  fullscreen  four fullscreen toggles.

What the summary gives, per scenario (median, p95 and worst of the rounds):
  first_frame_ms     from launch to the first presentation (startup, opening the file included);
  input_ms           from an input (mouse, key) to the presentation that shows it (input_us column);
  seek_ms            from a seek key to the first new frame on the other side;
  render_new_ms      composition time of a new frame (render_us), interface included when it is there;
  render_resize_ms   time of a presentation at a new size ("t" in why);
  gap_max_ms         the longest interval between two presentations: what the eye sees as a freeze;
  lost               frames missed or skipped during the scenario.

The clocks: --stats' host_us is the system's monotonic clock (steady_clock), the same as Python's
time.monotonic() on Linux and on Windows; the launch is therefore dated on the same scale.
"""
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

SECONDS = 20
SCENARIOS = {
    "idle": [],
    "bar": [f"{4 + i * 0.25:.2f}:mouse={0.2 + 0.6 * (i % 20) / 20:.2f}x0.95" for i in range(48)],
    "menu": ["4:p"] + [f"{5 + i * 0.5:.1f}:wheel={-1 if i % 4 < 2 else 1}" for i in range(16)] + ["14:p"],
    "seek": [f"{4 + i * 3}:Right" for i in range(5)],
    "resize": [f"{4 + i * 0.5:.1f}:size={1280 if i % 2 == 0 else 960}x{720 if i % 2 == 0 else 540}"
               for i in range(24)],
    "fullscreen": [f"{4 + i * 3}:f" for i in range(4)],
}
RUN_NAME = re.compile(r"[a-z]+-round\d+\.tsv")  # not the .gpu.tsv files --stats writes next to it
SEEK_JUMP_US = 2_000_000  # a seek: the pts moves at least 2 s further than the clock
SEEK_WINDOW_US = 3_000_000  # and the arrival frame shows within 3 s of the key


def percentile(values, p):
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100.0
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def read_stats(path):
    with open(path, encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        if "input_us" not in header:
            raise ValueError(f"{path}: no input_us column (player too old)")
        rows = []
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) == len(header):
                rows.append(dict(zip(header, fields)))
    return rows


def measure(rows, launched_us=None):
    """The measurements of a pass, from the --stats lines."""
    num = lambda row, key: int(row[key])  # noqa: E731
    out = {}
    if not rows:
        return out
    if launched_us is not None:
        out["first_frame_ms"] = [(num(rows[0], "host_us") - launched_us) / 1000]
    out["input_ms"] = [num(r, "input_us") / 1000 for r in rows if num(r, "input_us") > 0]
    out["render_new_ms"] = [num(r, "render_us") / 1000 for r in rows if r["fresh"] == "1"]
    out["render_resize_ms"] = [num(r, "render_us") / 1000 for r in rows if "t" in r["why"]]
    hosts = [num(r, "host_us") for r in rows]
    out["gap_max_ms"] = [max((b - a for a, b in zip(hosts, hosts[1:])), default=0) / 1000]
    # A skipped frame raises both counters: the larger rise, as the player counts (lost_frames, frame_stats.h).
    out["lost"] = [max(num(rows[-1], key) - num(rows[0], key) for key in ("missing", "dropped"))]
    # The seek: the input seen by input_us dates the key; the arrival is the first new frame, within
    # SEEK_WINDOW_US, whose pts moved at least SEEK_JUMP_US more than the elapsed time (playback alone does
    # not count).
    seeks = []
    fresh = [r for r in rows if r["fresh"] == "1"]
    pressed = [num(r, "host_us") - num(r, "input_us") for r in rows if num(r, "input_us") > 0]
    for key_us in pressed:
        before = [r for r in fresh if num(r, "host_us") <= key_us]
        if not before:
            continue
        origin_pts, origin_host = num(before[-1], "pts_us"), num(before[-1], "host_us")
        jumped = lambda r: (num(r, "pts_us") - origin_pts) - (num(r, "host_us") - origin_host) >= SEEK_JUMP_US  # noqa: E731
        after = next((r for r in fresh if key_us < num(r, "host_us") <= key_us + SEEK_WINDOW_US and jumped(r)),
                     None)
        if after is not None:
            seeks.append((num(after, "host_us") - key_us) / 1000)
    out["seek_ms"] = seeks
    return out


def summary_line(name, values):
    if not values:
        return f"  {name:18} —"
    return (f"  {name:18} median {statistics.median(values):8.1f}   p95 {percentile(values, 95):8.1f}"
            f"   worst {max(values):8.1f}   (n={len(values)})")


def summarize(folder):
    lines = []
    for scenario in SCENARIOS:
        merged = {}
        runs = sorted(f for f in os.listdir(folder) if RUN_NAME.fullmatch(f) and f.startswith(scenario + "-"))
        for run in runs:
            launched = None
            mark = os.path.join(folder, run[:-4] + ".launch")
            if os.path.exists(mark):
                with open(mark, encoding="utf-8") as handle:
                    launched = int(handle.read().strip())
            for key, values in measure(read_stats(os.path.join(folder, run)), launched).items():
                merged.setdefault(key, []).extend(values)
        if not runs:
            continue
        lines.append(f"{scenario} ({len(runs)} rounds)")
        for key in ("first_frame_ms", "input_ms", "seek_ms", "render_new_ms", "render_resize_ms",
                    "gap_max_ms", "lost"):
            lines.append(summary_line(key, merged.get(key, [])))
    return "\n".join(lines)


def run(kirari, video, folder, start, rounds, chosen, extra):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "context.txt"), "w", encoding="utf-8") as handle:
        version = subprocess.run([kirari, "--version"], capture_output=True, text=True, check=False)
        handle.write(f"date: {time.strftime('%Y-%m-%dT%H:%M:%S')}\nkirari: {version.stdout.strip()}\n"
                     f"video: {os.path.basename(video)} at {start} s\noptions: {' '.join(extra)}\n")
    data = tempfile.mkdtemp(prefix="interface-bench-")
    try:
        for round_no in range(1, rounds + 1):
            for scenario in chosen:
                base = os.path.join(folder, f"{scenario}-round{round_no}")
                command = [kirari, "play", video, f"--start={start}", f"--seconds={SECONDS}", "--mute",
                           "--no-resume", "--window=1280x720", f"--data-dir={data}", f"--stats={base}.tsv"]
                if SCENARIOS[scenario]:
                    command.append("--keys=" + ",".join(SCENARIOS[scenario]))
                command += extra
                launched_us = time.monotonic_ns() // 1000
                with open(base + ".log", "w", encoding="utf-8") as log:
                    code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                          check=False).returncode
                with open(base + ".launch", "w", encoding="utf-8") as mark:
                    mark.write(str(launched_us))
                print(f"{scenario} round {round_no}: code {code}", flush=True)
    finally:
        shutil.rmtree(data, ignore_errors=True)
    print(summarize(folder))


def selftest():
    header = ["seq", "host_us", "pts_us", "fresh", "render_us", "why", "missing", "dropped", "input_us"]
    rows = [
        [1, 1_000_000, 0, 1, 2000, "i", 0, 0, 0],
        [2, 1_041_000, 41_000, 1, 2500, "i", 0, 0, 0],
        [3, 1_050_000, 41_000, 0, 3000, "u", 0, 0, 8000],       # key at 1,042,000
        [4, 1_200_000, 5_041_000, 1, 2600, "i", 1, 0, 0],       # seek arrival: 158 ms
        [5, 1_300_000, 5_082_000, 1, 9000, "it", 1, 0, 0],
    ]
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "seek-round1.tsv")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\t".join(header) + "\n")
            for row in rows:
                handle.write("\t".join(str(v) for v in row) + "\n")
        got = measure(read_stats(path), launched_us=500_000)
        assert got["first_frame_ms"] == [500.0], got
        assert got["input_ms"] == [8.0], got
        assert got["seek_ms"] == [158.0], got
        assert got["render_resize_ms"] == [9.0], got
        assert got["gap_max_ms"] == [150.0], got
        assert got["lost"] == [1], got
        with open(os.path.join(folder, "seek-round1.launch"), "w", encoding="utf-8") as mark:
            mark.write("500000")
        assert "seek (1 rounds)" in summarize(folder)
    print("interface_bench: self-test passed")


def main(argv):
    if argv[:1] == ["--selftest"]:
        selftest()
        return 0
    if argv[:1] == ["--resume"] and len(argv) == 2:
        print(summarize(argv[1]))
        return 0
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    options = dict(a[2:].split("=", 1) for a in own if a.startswith("--") and "=" in a)
    if not {"kirari", "video", "output"} <= options.keys():
        print(__doc__, file=sys.stderr)
        return 2
    chosen = options.get("scenarios", ",".join(SCENARIOS)).split(",")
    unknown = [s for s in chosen if s not in SCENARIOS]
    if unknown:
        print(f"unknown scenarios: {', '.join(unknown)}", file=sys.stderr)
        return 2
    run(options["kirari"], options["video"], options["output"], options.get("start", "120"),
        int(options.get("rounds", "3")), chosen, extra)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
