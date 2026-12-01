#!/usr/bin/env python3
"""Prépare le second témoin à part ; le candidat ne charge jamais le moteur entier."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import run as split

sys.path.insert(0, str(split.HERE.parent))
import run_gmfss_canaries as prior

SOURCE = split.CAMPAIGN / 'lot2-combine-export-20261128/source-cut.mkv'
FRAME_BYTES = 2 * 3 * 1080 * 1920


def check_images(case):
    receipt = json.loads((case / 'images/inputs.json').read_text())
    frames = receipt['frames']
    split.require(receipt['source_sha256'] == split.SECOND_SOURCE_SHA and receipt['first'] == split.SECOND_FIRST and
                  receipt['shape'] == [1, 3, 1080, 1920] and receipt['dtype'] == '<f2' and
                  [r['pts'] for r in frames] == split.SECOND_PTS and
                  [r['sha256'] for r in frames] == split.SECOND_FRAME_SHAS and
                  [r['file'] for r in frames] == ['A.f16', 'B.f16', 'C.f16'] and
                  len({r['sha256'] for r in frames}) == 3 and all(r['min'] < r['max'] for r in frames),
                  'triplet réel distinct invalide')
    for frame in frames:
        split.attest(case / 'images' / frame['file'], frame['sha256'], FRAME_BYTES)
    return receipt


def decode(case):
    split.attest(SOURCE, split.SECOND_SOURCE_SHA)
    case.mkdir()
    split.run(case, 'decode', [sys.executable, '-B', split.ROOT / 'tools/bench/gmfss_same_route_inputs.py',
                               SOURCE, case / 'images', '--first', split.SECOND_FIRST], seconds=45)
    return check_images(case)


def capture(case, allow_graphics_load=False):
    check_images(case)
    split.require(case.parent == Path('/dev/shm') and shutil.disk_usage(case).free > 768 * split.MIB,
                  'le témoin GPU exige un dossier provisoire direct sous /dev/shm')
    split.require(not any((case / name).exists() for name in ('inputs', 'oracle', 'reference113.f16', 'capture.log')),
                  'témoin GPU partiel ou existant : conserver les preuves, ne pas écraser')
    # Ici aucun constructeur ni chrono : l'utilisateur peut réserver une capture de fidélité sur bureau partagé.
    # Le froid IFNet et les bancs conservent la garde de repos stricte.
    with split.gpu_lock(quiet=not allow_graphics_load), tempfile.TemporaryDirectory(dir=case, prefix='cache113-') as scratch:
        digests, cache = prior.identities()
        source_cache = Path(scratch)
        # Le cache de PAIRE seulement : ne pas déposer le plan de fusion dans le cache du capteur.
        for path in cache:
            if path != prior.REFERENCE:
                for source in (path, path.with_suffix('.engine.sha256')):
                    if source.is_file():
                        shutil.copy2(source, source_cache / source.name)
        prior.run(case, 'capture', [split.PRIOR / 'gmfss_fusion_seed', prior.MODULE, source_cache,
                                   prior.PAIR, digests[prior.PAIR],
                                   *(case / 'images' / f'{s}.f16' for s in 'ABC'), 0, case / 'inputs'],
                  runtime='113', deadline=90)
        for path, digest in cache.items():
            if path != prior.REFERENCE:
                split.attest(source_cache / path.name, digest)
        prior.run(case, 'oracle', [sys.executable, '-B', prior.ORACLE, '--model', split.MODEL, '--inputs',
                                  case / 'inputs', '--out', case / 'oracle', '--fp32-tools',
                                  split.ROOT / 'tools/bench/qualite', '--threads', 3], deadline=120)
        baseline = case / 'reference113.f16'
        # Uniquement le témoin 11.3, dans ce processus séparé ; jamais une dépendance du probe candidat.
        prior.infer(case, 'ref113', prior.REFERENCE, case / 'inputs', baseline, '113')
        split.validate_fixture(case / 'inputs', case / 'oracle', baseline, split.sha(baseline))
        split.dump(case / 'reference113.json', {'reference113': digests[prior.REFERENCE],
                   'source_receipt_sha256': split.sha(case / 'images/inputs.json'),
                   'oracle_receipt_sha256': split.sha(case / 'oracle/oracle.json'),
                   'output_sha256': split.sha(baseline)})
        split.compare(case, 'reference113-gate', split.second_fixture(case), baseline)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case', type=Path)
    p.add_argument('--capture-local-authorized', action='store_true')
    p.add_argument('--allow-graphics-load', action='store_true', help='capture fonctionnelle seule, aucun chrono')
    p.add_argument('--check-images', action='store_true')
    a = p.parse_args()
    case = a.case.resolve()
    if a.allow_graphics_load and not a.capture_local_authorized:
        p.error('--allow-graphics-load exige --capture-local-authorized')
    if a.capture_local_authorized:
        capture(case, a.allow_graphics_load)
    elif a.check_images:
        print(json.dumps(check_images(case)))
    else:
        print(json.dumps(decode(case)))


if __name__ == '__main__':
    main()
