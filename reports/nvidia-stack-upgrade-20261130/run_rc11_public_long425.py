#!/usr/bin/env python3
"""Unique reprise longue RIFE 4.25 ×7 du paquet public, cache seul."""

import argparse
import fcntl
import json
from pathlib import Path

import run_rc11_public_extended as base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-authorized', action='store_true', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--hdr', action='store_true', help='contrôle HDR/grade distinct, 20 secondes')
    a = p.parse_args()
    out = a.out.resolve()
    base.require(out.parent == base.UP and not out.exists(), 'sortie inattendue')
    old = base.UP / 'rc11-published-extended-20261130'
    work = base.scratch()
    label = 'hdr1080' if a.hdr else 'sdr1080'
    receipt = json.loads((old / f'{label}.command.json').read_text())
    prior = json.loads((old / f'{label}.result.json').read_text())
    profile = Path(receipt['profile'])
    base.require(profile.is_relative_to(work) and receipt['grade'] == a.hdr and len(receipt['plans']) == 11 and
                 receipt['plans'] == prior['plans'] and base.sha(Path(receipt['argv'][2])) == receipt['source_sha256'],
                 'témoin source/cache non authentifié')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1, (base.ROOT / 'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for lock in (l1, l2):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base.require(base.plan_hashes(profile / 'cache/kirari/engines') == prior['plans'], 'cache modifié')
        out.mkdir()
        for i, arg in enumerate(receipt['argv']):
            if arg.startswith('--seconds='):
                receipt['argv'][i] = '--seconds=20' if a.hdr else '--seconds=45'
            elif arg.startswith('--stats='):
                receipt['argv'][i] = f'--stats={out / label}.tsv'
            elif arg.startswith('--bench-out='):
                receipt['argv'][i] = f'--bench-out={out / label}.toml'
        base.dump(out / f'{label}.command.json', receipt)
        base.run_case(out, work, label)


if __name__ == '__main__':
    main()
