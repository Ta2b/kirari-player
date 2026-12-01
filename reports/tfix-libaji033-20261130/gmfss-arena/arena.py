"""Prototype CPU de placement à adresses fixes ; aucun import CUDA."""
from dataclasses import dataclass
from pathlib import Path
import argparse
import collections
import hashlib
import json

ALIGNMENT = 256


def align(n):
    return (n + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


@dataclass(frozen=True)
class Region:
    first: int
    last: int
    offset: int
    size: int

    def active(self, first, last):
        return self.first <= last and first <= self.last


def plan(zone, regions, requests):
    """requests = (first, last, bytes), inclusifs ; disjoints dans le temps.

    Les appels fusionnés doivent fournir les vies étendues et union des touches.
    Le placement ne déplace jamais un tenseur existant ; None = sans scratch.
    La zone hors activation est partagée, jamais plusieurs fallbacks concurrents.
    """
    assert align(zone) == zone and zone >= 0
    for r in regions:
        assert r.first <= r.last and r.offset >= 0 and r.size > 0
        assert align(r.offset) == r.offset and align(r.size) == r.size
        assert r.offset + r.size <= zone
    for i, a in enumerate(regions):
        for b in regions[:i]:
            if a.active(b.first, b.last):
                assert a.offset + a.size <= b.offset or b.offset + b.size <= a.offset
    fallback = 0
    offsets = []
    prev = None
    for first, last, size in requests:
        assert first <= last and size >= 0 and (prev is None or prev < first)
        prev = last
        size = align(size)
        if size == 0:
            offsets.append(None)
            continue
        offset = 0
        live = sorted((r.offset, r.offset + r.size) for r in regions if r.active(first, last))
        for lo, hi in live:
            if offset + size <= lo:
                break
            offset = max(offset, hi)
        if offset + size > zone:
            offset = zone
            fallback = max(fallback, size)
        offsets.append(offset)
    return offsets, fallback


def partial(split, oh, ow, phases, cout):
    assert split >= 1 and min(oh, ow, phases, cout) > 0
    return align(split * oh * ow * phases * cout * 4) if split > 1 else 0


def audit(path):
    data = path.read_bytes()
    header, *rows = data.decode().splitlines()
    assert header == 'kirari-gmfss-conv 1' and rows
    entries = [tuple(map(int, row.split())) for row in rows]
    assert all(len(r) == 10 and r[5] >= 1 for r in entries)
    keys = [(r[0], r[1]) for r in entries]
    assert keys == sorted(set(keys))
    splits = collections.Counter(r[5] for r in entries)
    return dict(name=path.name, sha256=hashlib.sha256(data).hexdigest(),
                rows=len(entries), max_layer=max(r[0] for r in entries),
                split=dict(sorted(splits.items())),
                partial_bytes_for_attested_rows=0 if splits.keys() == {1} else None)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('files', nargs='+', type=Path)
    paths = args.parse_args().files
    print(json.dumps([audit(p) for p in paths], indent=2))
