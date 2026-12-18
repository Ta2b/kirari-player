#!/usr/bin/env python3
"""Endurance bench: a single player plays episodes one after the other for hours, and memory, VRAM, handles and
the log are recorded every minute. Linux and Windows, Python only (no package).

  python3 tools/bench/endurance.py --video=EPISODE.mkv --output=FOLDER [--hours=8] [--kirari=PATH]
                                   [--interval=60] [-- PLAYER OPTIONS]

The output folder receives 400 links to the same video (ep001.mkv, ep002.mkv...): playback moves on to the next
episode (next_episode setting in a play.toml of the bench's own), so the chain reopens at each episode, like an
evening of a series. The player is stopped after the requested hours.

Output: releves.tsv (one line per record), rapport.md (slopes after the first hour and verdict), and the bench's
settings folder with kirari.log. The verdict fails when a slope exceeds its ceiling: a leak of one handle per
episode or of a few MB per hour shows over 8 h, not over a minute.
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
CEILINGS = {"rss_mio": 32.0, "vram_mio": 64.0, "poignees": 20.0}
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


def memory_and_handles(pid: int):
    """Resident memory (MiB) and the number of handles (open files on Linux)."""
    if sys.platform.startswith("linux"):
        rss = 0.0
        with open(f"/proc/{pid}/status", encoding="utf-8") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 1024
        return rss, len(os.listdir(f"/proc/{pid}/fd"))
    if sys.platform == "win32":
        output = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"$p = Get-Process -Id {pid}; \"$($p.WorkingSet64) $($p.HandleCount)\""],
            capture_output=True, text=True, check=False).stdout.split()
        if len(output) == 2:
            return int(output[0]) / (1024 * 1024), int(output[1])
    return float("nan"), -1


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
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hours", type=float, default=8.0)
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--kirari", default="kirari")
    parser.add_argument("options", nargs="*")
    args = parser.parse_args()

    output = args.output.resolve()
    episodes = output / "episodes"
    settings = output / "reglages"
    link_(args.video.resolve(), episodes)
    settings.mkdir(parents=True, exist_ok=True)
    (settings / "play.toml").write_text("version = 2\n[general]\nnext_episode = true\n", encoding="utf-8")

    command = [args.kirari, "play", str(episodes / f"ep001{args.video.suffix}"), "--fullscreen", "--no-resume",
                f"--data-dir={settings}", *args.options]
    start_ = time.monotonic()
    end = start_ + args.hours * 3600
    readings = []
    with open(output / "lecteur.txt", "w", encoding="utf-8") as console, \
            open(output / "releves.tsv", "w", encoding="utf-8") as tsv:
        tsv.write("secondes\trss_mio\tvram_mio\tpoignees\tjournal_mio\n")
        player = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=console, stderr=subprocess.STDOUT)
        while time.monotonic() < end and player.poll() is None:
            time.sleep(args.interval)
            if player.poll() is not None:
                break
            try:
                rss, handles = memory_and_handles(player.pid)
            except OSError:
                break
            line = (time.monotonic() - start_, rss, vram_mio(), handles, log_mib(settings))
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
    lines.append("| reading | start | end | slope per hour (after 1 h) | ceiling |")
    lines.append("|---|---|---|---|---|")
    for column, name in ((1, "rss_mio"), (2, "vram_mio"), (3, "poignees")):
        p = slope([(r[0], r[column]) for r in stable_ones])
        values = [r[column] for r in readings]
        content = "—" if p is None else f"{p:+.1f}"
        first, last = (f"{values[0]:.1f}", f"{values[-1]:.1f}") if values else ("—", "—")
        lines.append(f"| {name} | {first} | {last} | {content} | {CEILINGS[name]} |")
        if p is not None and p > CEILINGS[name]:
            failure.append(f"{name} rises by {p:.1f} per hour (ceiling {CEILINGS[name]})")
    size = max((r[4] for r in readings), default=0.0)
    lines.append(f"| journal_mio | | {size:.1f} | | {LOG_MAX_MIB} at most |")
    if size > LOG_MAX_MIB:
        failure.append(f"the log weighs {size:.1f} MiB")
    episodes_vus = episodes_log(settings)
    lines += ["", f"episodes chained (log): {episodes_vus}", "",
               "verdict: " + ("passed" if not failure else "failed"), *[f"- {e}" for e in failure]]
    (output / "rapport.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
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
