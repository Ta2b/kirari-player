#!/usr/bin/env python3
"""Reference clips of the benches (tools/bench/clips.toml): extract them from a local episode and check their SHA256.

The videos never go into the repository (rights): the manifest only keeps the identifier and a neutral title of
the source, the start, the duration and the fingerprint of each excerpt. The clips live outside the repository,
in the folder given by --folder (for example ~/kirari/clips). A source's fingerprint, which would designate a
machine's exact file, stays outside the repository: in sources.toml of that folder ([sources] id = "sha256"), read
before extraction if it exists.

  python3 tools/bench/clips.py extract --source re-zero-s4e18=/path/episode.mkv --folder ~/kirari/clips
  python3 tools/bench/clips.py verify --folder ~/kirari/clips
  python3 tools/bench/clips.py fingerprints --folder ~/kirari/clips   # rewrites the SHA256 values (new clip)

The excerpt is a copy of the video stream without re-encoding, in bitexact mode (without the tool's version in the
container): with the same source and the same major version of FFmpeg, the fingerprint is stable.
"""

import argparse
import hashlib
import re
import subprocess
import sys
import tomllib
from pathlib import Path

MANIFEST = Path(__file__).with_name("clips.toml")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest():
    with open(MANIFEST, "rb") as f:
        return tomllib.load(f)


def file_name(clip):
    return f"{clip['name']}.mkv"


def extract(args):
    m = read_manifest()
    sources = dict(s.split("=", 1) for s in args.source)
    folder = Path(args.folder).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    known_values = {s["id"] for s in m["sources"]}
    locales = {}
    local_file = folder / "sources.toml"
    if local_file.exists():
        with open(local_file, "rb") as f:
            locales = tomllib.load(f).get("sources", {})
    for ident, file_path in sources.items():
        if ident not in known_values:
            sys.exit(f"source unknown to the manifest: {ident}")
        expected = locales.get(ident)
        if expected and not args.no_source_check and sha256(file_path) != expected:
            sys.exit(f"{ident}: the given file is not the one of {local_file} (different SHA256)")
    for clip in m["clips"]:
        if clip["source"] not in sources:
            print(f"{clip['name']}: source {clip['source']} not given, skipped")
            continue
        output = folder / file_name(clip)
        command = ["ffmpeg", "-v", "error", "-y", "-ss", str(clip["start"]), "-t", str(clip["duration"]),
                    "-i", sources[clip["source"]], "-map", "0:v:0", "-c", "copy", "-map_metadata", "-1",
                    "-map_chapters", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact", str(output)]
        subprocess.run(command, check=True)
        print(f"{clip['name']}: {output}")
    return verifier(args)


def verifier(args):
    m = read_manifest()
    folder = Path(args.folder).expanduser()
    bad = 0
    for clip in m["clips"]:
        f = folder / file_name(clip)
        if not f.exists():
            print(f"{clip['name']}: missing")
            bad += 1
            continue
        ok = sha256(f) == clip["sha256"]
        print(f"{clip['name']}: {'conforms' if ok else 'CHECKSUM DIFFERS'}")
        bad += not ok
    return 1 if bad else 0


def fingerprints(args):
    folder = Path(args.folder).expanduser()
    lines = MANIFEST.read_text(encoding="utf-8").splitlines(keepends=True)
    name = None
    for i, line in enumerate(lines):
        if line.startswith("[["):
            name = None
        elif line.startswith("name = "):
            name = line.split('"')[1]
        elif line.startswith("sha256 = ") and name is not None:
            f = folder / file_name({"name": name})
            if f.exists():
                lines[i] = f'sha256 = "{sha256(f)}"\n'
    MANIFEST.write_text("".join(lines), encoding="utf-8")
    return 0


def personal_path(text):
    """A home folder (Linux, macOS, ~) or a Windows drive path, with one backslash as written in a file."""
    return re.search(r"/home/|/Users/|[A-Za-z]:\\|~/", text) is not None


def selftest():
    # The guard itself: a Windows path written as a user writes it is caught.
    assert personal_path("source = 'C:\\Users\\x\\a.mkv'"), "C:\\Users\\x not caught"
    m = read_manifest()
    names = [c["name"] for c in m["clips"]]
    assert len(names) == len(set(names)), "duplicate clip names"
    ids = {s["id"] for s in m["sources"]}
    for s in m["sources"]:
        assert "sha256" not in s, f"{s['id']}: a source's checksum stays out of the repository (local sources.toml)"
    for c in m["clips"]:
        assert c["source"] in ids, c["name"]
        assert c["duration"] > 0 and c["start"] >= 0, c["name"]
        assert re.fullmatch(r"[0-9a-f]{64}", c["sha256"]), c["name"]
        assert c["exercises"], c["name"]
    # No personal path in the manifest (rights and privacy).
    content = MANIFEST.read_text(encoding="utf-8")
    assert not personal_path(content), "personal path in clips.toml"
    print(f"clips.toml: {len(names)} clips, {len(ids)} source(s), conforms")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true", help="check the manifest only (CI)")
    sub = p.add_subparsers(dest="action")
    e = sub.add_parser("extract")
    e.add_argument("--source", action="append", default=[], help="id=path of the local episode")
    e.add_argument("--folder", required=True)
    e.add_argument("--no-source-check", action="store_true", help="do not check the local SHA256 of the source")
    v = sub.add_parser("verify")
    v.add_argument("--folder", required=True)
    h = sub.add_parser("fingerprints")
    h.add_argument("--folder", required=True)
    a = p.parse_args()
    if a.selftest:
        return selftest()
    actions = {"extract": extract, "verify": verifier, "fingerprints": fingerprints}
    if a.action not in actions:
        p.print_help()
        return 2
    return actions[a.action](a)


if __name__ == "__main__":
    sys.exit(main())
