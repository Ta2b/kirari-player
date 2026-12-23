#!/usr/bin/env python3
"""Known vulnerabilities of the shipped libraries that read bytes from outside: FFmpeg, libass, dav1d, FreeType,
HarfBuzz, fribidi, zlib, SDL, libplacebo. Each shipped version is brought back to its commit, then asked of OSV
(https://osv.dev), which files security advisories (CVE, OSS-Fuzz) by affected commits; those of dav1d name no
commit, it is asked by its version (BY_VERSION).

  tools/ci/deps_vulns.py

Versions read: tools/deps/linux-from-source.sh (Linux), the ports of Windows (deps_lag.py, shipped_version: ports/,
then the overrides of vcpkg.json, then its baseline) and ports/libass (Windows); libdav1d and libsvtav1enc of the Linux package come from
Ubuntu 24.04 (APT_PLAYER of versions.env): their installed version is asked of dpkg, then of OSV in the Ubuntu
ecosystem. The advisories set aside on purpose, with their reason, are in tools/ci/deps-vulns-ignore.txt. Writes a
Markdown table; code 0 if nothing is open, 1 otherwise, 2 if the survey could not be made (network).
"""
import json
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deps_lag import ROOT, ls_remote, port_version, shipped_version  # noqa: E402

OSV = "https://api.osv.dev/v1/query"
# The vcpkg ports that touch hostile bytes, their repository and the name of a version's tag.
PORTS = {
    "ffmpeg": ("https://github.com/FFmpeg/FFmpeg", lambda v: f"n{v}"),
    "freetype": ("https://github.com/freetype/freetype", lambda v: "VER-" + v.replace(".", "-")),
    "harfbuzz": ("https://github.com/harfbuzz/harfbuzz", lambda v: v),
    "fribidi": ("https://github.com/fribidi/fribidi", lambda v: f"v{v}"),
    "zlib": ("https://github.com/madler/zlib", lambda v: f"v{v}"),
    "sdl3": ("https://github.com/libsdl-org/SDL", lambda v: f"release-{v}"),
    # Shipped under Windows too: through libass (libunibreak), libplacebo (lcms2) and FreeType (libpng).
    "libunibreak": ("https://github.com/adah1972/libunibreak", lambda v: "libunibreak_" + v.replace(".", "_")),
    "lcms": ("https://github.com/mm2/Little-CMS", lambda v: f"lcms{v}"),
    "libpng": ("https://github.com/pnggroup/libpng", lambda v: f"v{v}"),
}
# Asked by version, in a distribution of OSV: a question by commit finds nothing for them, not even in a version
# known to be vulnerable (dav1d 1.3.0 and CVE-2024-1580). Debian's testing suite takes the fixes with upstream's
# releases: its versions compare with upstream's, but for the package revision (version_query).
BY_VERSION = {"dav1d": "Debian:14"}
# What linux-from-source.sh builds and the package ships.
LINUX = {"ffmpeg", "libass", "libplacebo", "sdl3", "libunibreak"}


def tag_commit(url, tag):
    refs = dict((ref, sha) for sha, ref in ls_remote(url, f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"))
    return refs.get(f"refs/tags/{tag}^{{}}") or refs.get(f"refs/tags/{tag}")


# The libraries the Linux package copies from Ubuntu (binary package, source package in OSV). FriBidi and
# lcms2 also come from the build image: the package ships them (package-linux.sh does not list them among the
# system libraries); FreeType, HarfBuzz and zlib are those of the user's system.
UBUNTU = {"libdav1d7": "dav1d", "libsvtav1enc1d1": "svt-av1", "libfribidi0": "fribidi", "liblcms2-2": "lcms2"}
UBUNTU_ECOSYSTEM = "Ubuntu:24.04:LTS"


def vulns(query):
    found, token = [], None
    while True:
        body = dict(query, page_token=token) if token else query
        request = urllib.request.Request(OSV, data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.load(response)
        found += data.get("vulns", [])
        token = data.get("next_page_token")
        if not token:
            return found


def version_query(port, version):
    # A fix is filed under the package that brings it ("1.4.0-1"), which sorts after the bare "1.4.0": asked
    # without a revision, the very release that fixes an advisory would be reported as affected.
    return {"package": {"name": port, "ecosystem": BY_VERSION[port]}, "version": f"{version}-1"}


def ubuntu_version(package):
    if not shutil.which("dpkg-query"):
        return None
    done = subprocess.run(["dpkg-query", "-W", "-f=${Version}", package], capture_output=True, text=True)
    return done.stdout.strip() or None


def shipped():
    """(component, version, origin, OSV query) of each shipped library; query None: not found."""
    out = []
    script = (ROOT / "tools/deps/linux-from-source.sh").read_text()
    for name, url, ref, commit in re.findall(r'^  "(\S+) (https://\S+) (\S+) ([0-9a-f]{40})"$', script, re.M):
        if name in LINUX:
            out.append((f"{name} (Linux)", ref, url, {"commit": commit}))
    manifest = json.loads((ROOT / "vcpkg.json").read_text())
    baseline = manifest["builtin-baseline"]
    for port in [*PORTS, *BY_VERSION]:
        version = shipped_version(manifest, port, baseline)
        if not version:
            # Offline, 404 or slow GitHub: the library was not checked. It is reported as not found (code 1)
            # rather than silently skipped, otherwise "No known vulnerability" would close the open issue.
            out.append((f"{port} (Windows)", "?", "vcpkg port unreadable", None))
            continue
        version = re.sub(r"#\d+$", "", str(version))
        if port in BY_VERSION:
            out.append((f"{port} (Windows)", version, BY_VERSION[port], version_query(port, version)))
            continue
        url, tag_of = PORTS[port]
        commit = tag_commit(url, tag_of(version))
        out.append((f"{port} (Windows)", version, url, {"commit": commit} if commit else None))
    portfile = (ROOT / "ports/libass/portfile.cmake").read_text()
    ref = re.search(r"REF ([0-9a-f]{40})", portfile)
    if ref:
        out.append(("libass (Windows)", ref.group(1)[:12], "ports/libass", {"commit": ref.group(1)}))
    for binary, source in UBUNTU.items():
        version = ubuntu_version(binary)
        query = {"package": {"name": source, "ecosystem": UBUNTU_ECOSYSTEM}, "version": version}
        out.append((f"{source} (Linux)", version or "?", UBUNTU_ECOSYSTEM, query if version else None))
    return out


def ignored():
    path = ROOT / "tools/ci/deps-vulns-ignore.txt"
    entries = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        line = line.strip()
        if line and not line.startswith("#"):
            vuln, _, reason = line.partition(" ")
            entries[vuln] = reason.strip()
    return entries


def main():
    skip = ignored()
    rows, unresolved = [], []
    for name, version, origin, query in shipped():
        if not query:
            unresolved.append(f"{name} {version} ({origin})")
            continue
        for vuln in vulns(query):
            ids = [vuln["id"], *vuln.get("aliases", [])]
            if any(i in skip for i in ids):
                continue
            text = vuln.get("summary") or vuln.get("details") or ""
            summary = text.splitlines()[0][:120] if text.strip() else "(no summary)"
            rows.append(f"| {name} | {version} | [{vuln['id']}](https://osv.dev/vulnerability/{vuln['id']}) | {summary} |")
    if unresolved:
        print("Versions not found (tag missing or port unreadable): " + ", ".join(unresolved) + "\n")
    if not rows:
        print("No known vulnerability in the shipped libraries.")
        return 1 if unresolved else 0
    print("| Library | Version | Advisory | Summary |\n|---|---|---|---|")
    print("\n".join(rows))
    return 1


# A survey that could not be made (OSV or GitHub unreachable, an answer that is not JSON) is neither "nothing
# found" (0) nor "advisories found" (1): the workflow leaves the issue as it is on this code.
UNREACHABLE = 2

if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"deps_vulns: survey impossible: {error}", file=sys.stderr)
        sys.exit(UNREACHABLE)
