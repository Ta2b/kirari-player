#!/usr/bin/env python3
"""Une seule copie par sorte de cache GitHub Actions.

Chaque lancement sauve ses caches sous une clé qui finit par le commit (40 chiffres hexadécimaux) ou par le numéro
du lancement : l'ancienne copie reste jusqu'à ce que GitHub chasse les plus anciennes au-delà de 10 Gio, et ce
sont alors des caches utiles qui partent. Ce script garde, par branche et par sorte (la clé sans ce suffixe), la
copie la plus récente, et efface les autres. Il lit et efface par `gh` (GITHUB_TOKEN avec actions: write).

  python3 tools/ci/prune-caches.py [--dry-run]
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

SUFFIX = re.compile(r"-?(?:[0-9a-f]{40}|\d{8,})$")


def kind(key: str) -> str:
    """La sorte d'un cache : sa clé sans le commit ni le numéro de lancement qui la terminent."""
    return SUFFIX.sub("", key)


def stale(caches: list[dict]) -> list[dict]:
    """Les copies à effacer : toutes sauf la plus récente de chaque (branche, sorte), et toutes celles d'une étiquette.

    Une release poussée par étiquette sauve ses caches sous refs/tags/… : seule cette étiquette pourrait les relire,
    et elle ne se relance pas ; ils prendraient environ 4 Gio du quota de 10 à chaque release complète.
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
    print(f"{len(caches)} caches, {total:.2f} Gio ; {len(old)} copies anciennes, {freed:.2f} Gio")
    for cache in old:
        print(f"  {'effacerait' if dry else 'efface'} : {cache['ref']} {cache['key']}")
        if not dry:
            subprocess.run(["gh", "cache", "delete", str(cache["id"])], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
