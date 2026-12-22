#!/usr/bin/env python3
"""Dependency lag: what vcpkg gives Windows (ports/ first, then vcpkg.json) against vcpkg's master, and each DEPS
entry of tools/deps/linux-from-source.sh against the latest tag of its repository.

  tools/ci/deps_lag.py [--bump]

Writes a Markdown table on the output; code 0 if nothing lags, 1 otherwise. --bump also sets vcpkg.json's baseline
to vcpkg's master (the scheduled job turns it into a pull request).
"""
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VCPKG = "https://github.com/microsoft/vcpkg"
# The ports the player pulls from vcpkg on Windows (vcpkg.json and their visible dependencies).
PORTS = ["sdl3", "imgui", "freetype", "harfbuzz", "fribidi", "ffmpeg", "dav1d", "spdlog", "tomlplusplus",
         "catch2", "vulkan-headers", "shaderc", "zlib", "libunibreak"]
# Kept on a series on purpose (the reason is beside DEPS in linux-from-source.sh): only its tags count as newer.
HELD = {"nv-codec-headers": "n13.0."}


def ls_remote(url, *refs):
    out = subprocess.run(["git", "ls-remote", url, *refs], check=True, capture_output=True, text=True).stdout
    return [line.split("\t") for line in out.splitlines()]


def version_of(manifest):
    for key in ("version", "version-semver", "version-string", "version-date"):
        if key in manifest:
            return manifest[key]
    return None


def port_version(commit, port):
    url = f"https://raw.githubusercontent.com/microsoft/vcpkg/{commit}/ports/{port}/vcpkg.json"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = json.load(response)
    except OSError:
        return None
    return version_of(data)


def shipped_version(manifest, port, commit):
    """The version Windows ships: the port of ports/ first, since vcpkg takes it whatever vcpkg.json says, then
    vcpkg.json's "overrides", then the port at the baseline.

    The weekly pull request advances the baseline while the overrides keep the pinned version: reading the
    baseline alone compared master's FFmpeg and not the one that reaches the user."""
    overlay = ROOT / "ports" / port / "vcpkg.json"
    if overlay.exists():
        return version_of(json.loads(overlay.read_text()))
    for override in manifest.get("overrides", []):
        if override["name"] == port:
            return override["version"]
    return port_version(commit, port)


def version_key(text):
    return [int(n) for n in re.findall(r"\d+", text)]


def latest_tag(url, current, held=None):
    # Tags of the same pattern as the current reference: "v1.2.3", "release-3.4.18"…
    prefix = held or re.match(r"^\D*", current).group(0)
    if not re.search(r"\d", current):
        return None
    tags = [ref.removeprefix("refs/tags/") for _, ref in ls_remote(url, f"refs/tags/{prefix}*")
            if not ref.endswith("^{}")]
    pattern = re.compile(re.escape(prefix) + r"[\d._]+$")
    stable = [t for t in tags if pattern.match(t)]
    return max(stable, key=version_key) if stable else None


def main():
    bump = "--bump" in sys.argv
    manifest_path = ROOT / "vcpkg.json"
    manifest = json.loads(manifest_path.read_text())
    baseline = manifest["builtin-baseline"]
    master = ls_remote(VCPKG, "refs/heads/master")[0][0]
    rows = []
    for port in PORTS:
        have, latest = shipped_version(manifest, port, baseline), port_version(master, port)
        if have and latest and have != latest:
            rows.append(f"| {port} (vcpkg) | {have} | {latest} |")
    script = (ROOT / "tools/deps/linux-from-source.sh").read_text()
    for name, url, ref in re.findall(r'^  "(\S+) (https://\S+) (\S+) [0-9a-f]{40}"$', script, re.M):
        latest = latest_tag(url, ref, HELD.get(name))
        if latest and version_key(latest) > version_key(ref):
            rows.append(f"| {name} (linux-from-source.sh) | {ref} | {latest} |")
    if not rows:
        print("No outdated dependency.")
        return 0
    print("| Dependency | Here | Latest |\n|---|---|---|")
    print("\n".join(rows))
    if bump and baseline != master:
        manifest_path.write_text(manifest_path.read_text().replace(baseline, master))
        print(f"\nvcpkg baseline: {baseline[:12]} → {master[:12]}.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
