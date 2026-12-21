#!/usr/bin/env python3
"""A single copy per kind of GitHub Actions cache.

Each run saves its caches under a key that ends with the commit (40 hexadecimal digits), with a hashFiles()
fingerprint (64 hexadecimal digits: the dependency and vcpkg caches) or with the run number:
the old copy stays until GitHub evicts the oldest beyond 10 GiB, and useful caches are then the ones that go.
This script keeps, per branch and per kind (the key without that suffix), the most recent copy, and deletes the
others. It reads and deletes through `gh` (GITHUB_TOKEN with actions: write).

  python3 tools/ci/prune-caches.py [--dry-run]
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

SUFFIX = re.compile(r"-?(?:[0-9a-f]{64}|[0-9a-f]{40}|\d{8,})$")
# The Windows keys name the runner image (ImageOS-ImageVersion, "win25-20251215.1.0"): its version changes about
# every week, and each one would otherwise stay a kind of its own, kept forever.
IMAGE_VERSION = re.compile(r"(-win\d+)-\d{8}(?:\.\d+)*(?=-|$)")


def kind(key: str) -> str:
    """A cache's kind: its key without the commit, fingerprint or run number that ends it, nor the version of
    the runner image."""
    return IMAGE_VERSION.sub(r"\1", SUFFIX.sub("", key))


def stale(caches: list[dict]) -> list[dict]:
    """The copies to delete: all but the most recent of each (branch, kind), and all those of a tag.

    A release pushed by tag saves its caches under refs/tags/…: only that tag could read them back, and it is not
    run again; they would take about 4 GiB of the 10 GiB quota at each complete release.
    """
    newest: dict[tuple[str, str], dict] = {}
    out = []
    for cache in sorted(caches, key=lambda c: c["createdAt"], reverse=True):
        group = (cache["ref"], kind(cache["key"]))
        if cache["ref"].startswith("refs/tags/") or group in newest:
            out.append(cache)
        else:
            newest[group] = cache
    return out


def main() -> int:
    dry = "--dry-run" in sys.argv[1:]
    listed = subprocess.run(["gh", "cache", "list", "--limit", "500", "--json", "id,key,ref,sizeInBytes,createdAt"],
                            capture_output=True, text=True, check=True)
    caches = json.loads(listed.stdout)
    old = stale(caches)
    total = sum(c["sizeInBytes"] for c in caches) / 2**30
    freed = sum(c["sizeInBytes"] for c in old) / 2**30
    print(f"{len(caches)} caches, {total:.2f} GiB; {len(old)} old copies, {freed:.2f} GiB")
    for cache in old:
        print(f"  {'would delete' if dry else 'deleting'}: {cache['ref']} {cache['key']}")
        if not dry:
            subprocess.run(["gh", "cache", "delete", str(cache["id"])], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
