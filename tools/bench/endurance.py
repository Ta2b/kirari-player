#!/usr/bin/env python3
"""Endurance bench: a single player plays episodes one after the other for hours, and memory, VRAM, handles and
the log are recorded every minute. Linux and Windows, Python only (no package).

  python3 tools/bench/endurance.py --video=EPISODE.mkv --output=FOLDER [--hours=8] [--kirari=PATH]
                                   [--interval=60] [-- PLAYER OPTIONS]
  python3 tools/bench/endurance.py --series=FOLDER --output=FOLDER [...]

With --video, the output folder receives 400 links to the same video (ep001.mkv, ep002.mkv...): playback moves on
to the next episode (next_episode setting in a play.toml of the bench's own), so the chain reopens at each
episode, like an evening of a series. Those links share one fingerprint and carry no series name: after the
first episode the shot cache, the verdict and the online services (AniList, AniSkip, AnimeThemes) have nothing
left to do. With --series, a folder of really distinct files named like a series ("Title - 01.mkv", remuxes of
different sizes) plays instead, which exercises those paths at each episode. The player is stopped after the
requested hours.

Output: readings.tsv (one line per record), report.md (slopes after the first hour, per hour and per episode,
and verdict), and the bench's settings folder with kirari.log. Memory is the private commit on Windows, which
Windows does not trim like the working set (the player reads the same, resource_usage.cpp). The verdict fails
when a slope exceeds its ceiling; handles and threads are judged per episode, so that one per episode shows
whatever the length of the episodes.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Slope ceilings, per hour, measured from the second hour on (warm-up, caches and engines loaded). Healthy
# playback stays flat within a few MB.
CEILINGS = {"rss_mio": 32.0, "vram_mio": 64.0, "handles": 20.0, "threads": 20.0}
# Per episode chained (after the first hour): a handle or a thread kept by each episode fails the bench.
PER_EPISODE_CEILINGS = {"handles": 0.5, "threads": 0.5}
LOG_MAX_MIB = 3 * 32 + 1  # kirari.log and its two rotated parts
LINKS = 400


def link_(video: Path, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(1, LINKS + 1):
        link = folder / f"ep{i:03d}{video.suffix}"
        if link.exists():
            continue
        try:
            os.link(video, link)  # hard link: no rights needed on Windows, on the same volume
        except OSError:
            os.symlink(video, link)


def memory_handles_threads(pid: int):
    """Memory (MiB: private on Linux, RssAnon + VmSwap as the player judges it, resource_usage.cpp; private
    commit on Windows), handles (open files on Linux), threads."""
    if sys.platform.startswith("linux"):
        fields = {}
        with open(f"/proc/{pid}/status", encoding="utf-8") as status:
            for line in status:
                key, _, value = line.partition(":")
                if key in ("RssAnon", "VmSwap", "VmRSS", "Threads"):
                    fields[key] = int(value.split()[0])
        # Mapped files and GPU buffers (VmRSS) are not a leak, and pages swapped out (zram) still are.
        if "RssAnon" in fields:
            private = fields["RssAnon"] + fields.get("VmSwap", 0)
        else:
            private = fields.get("VmRSS", 0)
        return private / 1024, len(os.listdir(f"/proc/{pid}/fd")), fields.get("Threads", -1)
    if sys.platform == "win32":
        output = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"$p = Get-Process -Id {pid}; \"$($p.PrivateMemorySize64) $($p.HandleCount) $($p.Threads.Count)\""],
            capture_output=True, text=True, check=False).stdout.split()
        if len(output) == 3:
            return int(output[0]) / (1024 * 1024), int(output[1]), int(output[2])
    return float("nan"), -1, -1


def vram_mio() -> float:
    """The VRAM used on the GPU (nvidia-smi), with the bench running alone; NaN without an NVIDIA driver."""
    if not shutil.which("nvidia-smi"):
        return float("nan")
    output = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=False).stdout.split()
    return float(output[0]) if output else float("nan")


def log_mib(settings: Path) -> float:
    return sum(f.stat().st_size for f in settings.glob("kirari*.log*")) / (1024 * 1024)


def slope(points):
    """Least squares: unit per hour; None with fewer than three points."""
    points = [(t, v) for t, v in points if v == v and v >= 0]
    if len(points) < 3:
        return None
    n = len(points)
    mt = sum(t for t, _ in points) / n
    mv = sum(v for _, v in points) / n
    num = sum((t - mt) * (v - mv) for t, v in points)
    den = sum((t - mt) ** 2 for t, _ in points)
    return num / den * 3600 if den else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--series", type=Path, help="a folder of distinct episodes named like a series")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hours", type=float, default=8.0)
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--kirari", default="kirari")
    parser.add_argument("options", nargs="*")
    args = parser.parse_args()

    output = args.output.resolve()
    episodes = output / "episodes"
    settings = output / "settings"
    if args.video:
        link_(args.video.resolve(), episodes)
        first_episode = episodes / f"ep001{args.video.suffix}"
    else:
        videos = sorted(f for f in args.series.resolve().iterdir() if f.is_file())
        if not videos:
            print(f"{args.series}: no episode", file=sys.stderr)
            return 2
        first_episode = videos[0]
    settings.mkdir(parents=True, exist_ok=True)
    (settings / "play.toml").write_text("version = 2\n[general]\nnext_episode = true\n", encoding="utf-8")

    command = [args.kirari, "play", str(first_episode), "--fullscreen", "--no-resume",
                f"--data-dir={settings}", *args.options]
    start_ = time.monotonic()
    end = start_ + args.hours * 3600
    readings = []
    with open(output / "player.txt", "w", encoding="utf-8") as console, \
            open(output / "readings.tsv", "w", encoding="utf-8") as tsv:
        tsv.write("seconds\trss_mio\tvram_mio\thandles\tlog_mib\tthreads\n")
        player = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=console, stderr=subprocess.STDOUT)
        while time.monotonic() < end and player.poll() is None:
            time.sleep(args.interval)
            if player.poll() is not None:
                break
            try:
                rss, handles, threads = memory_handles_threads(player.pid)
            except OSError:
                break
            line = (time.monotonic() - start_, rss, vram_mio(), handles, log_mib(settings), threads)
            readings.append(line)
            tsv.write("\t".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in line) + "\n")
            tsv.flush()
        code = player.poll()
        if code is None:
            player.terminate()
            try:
                player.wait(30)
            except subprocess.TimeoutExpired:
                player.kill()

    duration = (readings[-1][0] if readings else 0) / 3600
    stable_ones = [r for r in readings if r[0] >= 3600]
    lines = [f"# Endurance bench: {duration:.2f} h", "",
              f"command: `{' '.join(command)}`", ""]
    failure = []
    if code is not None:
        failure.append(f"the player stopped by itself (code {code}) after {duration:.2f} h")
    if duration < args.hours * 0.98:
        failure.append(f"short run: {duration:.2f} h of {args.hours} h")
    episodes_vus = episodes_log(settings)
    # Episodes per hour, to turn a slope per hour into a slope per episode.
    per_hour = episodes_vus / duration if duration > 0 else 0.0
    lines.append("| reading | start | end | slope per hour (after 1 h) | ceiling | per episode | ceiling |")
    lines.append("|---|---|---|---|---|---|---|")
    for column, name in ((1, "rss_mio"), (2, "vram_mio"), (3, "handles"), (5, "threads")):
        p = slope([(r[0], r[column]) for r in stable_ones])
        values = [r[column] for r in readings]
        content = "—" if p is None else f"{p:+.1f}"
        first, last = (f"{values[0]:.1f}", f"{values[-1]:.1f}") if values else ("—", "—")
        episode = p / per_hour if p is not None and per_hour > 0 else None
        episode_text = "—" if episode is None else f"{episode:+.2f}"
        episode_ceiling = PER_EPISODE_CEILINGS.get(name, "")
        lines.append(f"| {name} | {first} | {last} | {content} | {CEILINGS[name]} | {episode_text} | "
                     f"{episode_ceiling} |")
        # The resident memory is always readable: without a slope past the first hour, the sampler failed, and
        # a run without readings must not pass.
        if p is None and name == "rss_mio" and args.hours > 1:
            failure.append("rss_mio: fewer than three readings after the first hour, no slope to judge")
        if p is not None and p > CEILINGS[name]:
            failure.append(f"{name} rises by {p:.1f} per hour (ceiling {CEILINGS[name]})")
        if episode is not None and name in PER_EPISODE_CEILINGS and episode > PER_EPISODE_CEILINGS[name]:
            failure.append(f"{name} rises by {episode:.2f} per episode (ceiling {PER_EPISODE_CEILINGS[name]})")
    size = max((r[4] for r in readings), default=0.0)
    lines.append(f"| log_mib | | {size:.1f} | | {LOG_MAX_MIB} at most |")
    if size > LOG_MAX_MIB:
        failure.append(f"the log weighs {size:.1f} MiB")
    lines += ["", f"episodes chained (log): {episodes_vus}", "",
               "verdict: " + ("passed" if not failure else "failed"), *[f"- {e}" for e in failure]]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if not failure else 1


def episodes_log(settings: Path) -> int:
    total = 0
    for file in settings.glob("kirari*.log*"):
        with open(file, encoding="utf-8", errors="replace") as log_text:
            total += sum("next episode: " in line for line in log_text)
    return total


if __name__ == "__main__":
    sys.exit(main())
