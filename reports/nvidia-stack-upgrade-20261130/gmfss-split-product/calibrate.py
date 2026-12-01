#!/usr/bin/env python3
"""Qualification du certificat synthétique, témoin 11.3 puis IFNet+GridNet distinct.

Aucune mesure de durée ni conversion d'un résultat candidat en seuil.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zlib

from generate_oracle import fixture, NAMES

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'gmfss-ifnet-gridnet-split'))
import run as split
sys.path.insert(0, str(HERE.parent))
import run_gmfss_canaries as prior

ORACLE = HERE / 'oracle-sparse-v1'
ORACLE_SHA = '9792ec509781329280af30ffe816d0a04fe82db88269c2de6ac52dfd29f6153c'
COMPRESSED_SHA = '39f24411e28d4423d0d651f8ba25fba28a729b406893749a1f3009910992c135'
RED_REFERENCE = HERE / 'calibration-sparse-v1/reference113-gate.json'
RED_REFERENCE_SHA = '3e0eedfff884161cda2a30a71ecee8d075e4169b14b7234afd9ed5b94518a8e8'


def emit(target):
    split.attest(ORACLE / 'oracle.deflate', COMPRESSED_SHA, 5824371)
    receipt = json.loads((ORACLE / 'oracle.json').read_text())
    split.require(receipt['model_sha256'] == split.MODEL_SHA and receipt['providers'] == ['CPUExecutionProvider'] and
                  receipt['oracle_sha256'] == ORACLE_SHA and receipt['inputs'].keys() == split.SHAPES.keys(),
                  'oracle modèle ou contrat différent')
    target.mkdir()
    inputs, oracle = target / 'inputs', target / 'oracle'
    inputs.mkdir()
    oracle.mkdir()
    for name, shape in split.SHAPES.items():
        raw = fixture(shape, NAMES.index(name))
        path = inputs / f'{name}.f16'
        raw.tofile(path)
        split.attest(path, receipt['inputs'][name]['sha256'])
    raw = zlib.decompress((ORACLE / 'oracle.deflate').read_bytes(), -15)
    dest = oracle / 'out.f32'
    dest.write_bytes(raw)
    split.attest(dest, ORACLE_SHA, 26542080)
    split.dump(oracle / 'oracle.json', {'model_sha256': split.MODEL_SHA, 'providers': ['CPUExecutionProvider'],
        'inputs': receipt['inputs'], 'output': {'shape': list(split.OUT_SHAPE), 'dtype': 'float32',
                                              'sha256': ORACLE_SHA}})
    return inputs, oracle


def challenge(out, host, work, fixture_, identities):
    # Aucun seuil dérivé du candidat : le comparateur indépendant original
    # est repris intégralement. Seule la porte préalable du témoin, documentée
    # rouge, ne bloque plus ce challenge explicitement distinct.
    ifnet, plan = work / 'ifnet.onnx', work / 'ifnet.engine'
    split.run(out, 'extract', [host / 'extract-ifnet', 'extract', split.MODEL, ifnet])
    split.attest(ifnet, split.IFNET_SHA, split.IFNET_BYTES)
    layers = out / 'ifnet-builder.layers.json'
    split.run(out, 'cold', split.ifnet_builder_args(ifnet, plan, layers), seconds=240, exact_runtime=True,
              max_mib=192)
    split.require(0 < plan.stat().st_size <= 192 * split.MIB, 'plan hors budget')
    split.dump(out / 'identity.json', {'fusion_sha256': split.MODEL_SHA, 'ifnet_sha256': split.sha(ifnet),
        'plan_sha256': split.sha(plan), 'plan_bytes': plan.stat().st_size, 'probe_sha256': split.sha(host / 'run-split'),
        'runtime': {str(p): d for p, d in identities.items()}})
    candidate, inspected = work / 'synthetic.f16', out / 'synthetic.layers.json'
    split.run(out, 'synthetic-infer', [host / 'run-split', 'infer', split.MODEL, plan, fixture_[0], candidate,
                                        inspected], seconds=90, exact_runtime=True)
    split.compare(out, 'synthetic-compare', fixture_, candidate)
    split.dump(out / 'synthetic-inspector.json', split.inspect_files(layers, inspected))
    split.dump(out / 'decision.json', {'numerical_pass': True, 'reference_green': False,
        'scope': 'challenge synthétique indépendant, diagnostic plan élargi, pas de cadence ni promotion'})


def calibrate(out, host, work, challenge_red=False):
    inputs, oracle = emit(work / 'fixture')
    reference = work / 'reference113.f16'
    prior.identities()
    split.attest(prior.REFERENCE, split.REFERENCE113_SHA)
    prior.infer(out, 'reference113', prior.REFERENCE, inputs, reference, '113')
    fixture_ = inputs, oracle, reference, split.sha(reference)
    split.validate_fixture(*fixture_)
    # Ce passage écrit la borne uniquement depuis le témoin, avant le candidat.
    if challenge_red:
        split.attest(RED_REFERENCE, RED_REFERENCE_SHA)
        expected = json.loads(RED_REFERENCE.read_text())
        split.require(expected['valid'] is False and split.sha(reference) == expected['baseline_sha256'],
                      'témoin rouge historique non reproduit exactement')
        prior.run(out, 'reference113-gate', [sys.executable, '-B', split.COMPARE, '--oracle', oracle / 'out.f32',
                   '--baseline', reference, '--candidate', reference, '--out', out / 'reference113-gate.json'],
                  allowed=(1,), deadline=60)
        split.require(json.loads((out / 'reference113-gate.json').read_text()) == expected,
                      'métriques originales du témoin rouge différentes')
    else:
        split.compare(out, 'reference113-gate', fixture_, reference)
    gate = json.loads((out / 'reference113-gate.json').read_text())
    split.dump(out / 'certificate-bounds.json', {'fixture': 'gmfss-split-sparse-v1',
        'oracle_sha256': ORACLE_SHA, 'compressed_sha256': COMPRESSED_SHA, 'reference_plan_sha256': split.REFERENCE113_SHA,
        'reference_output_sha256': split.sha(reference), 'reference_green': gate['valid'],
        'baseline': gate['baseline'], 'bounds': gate['bounds']})
    identities = split.runtime_identity()
    if challenge_red:
        challenge(out, host, work, fixture_, identities)
    else:
        split.experiment(out, host, work, [('synthetic', fixture_)], identities, diagnostic=True, expanded=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--emit-only', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--host', type=Path)
    p.add_argument('--local-authorized', action='store_true')
    p.add_argument('--challenge-red-reference', action='store_true',
                   help='rejouer exactement le témoin rouge original, comparer candidat sans changer les seuils')
    args = p.parse_args()
    if args.emit_only:
        split.require(not args.local_authorized and args.out is None and args.host is None and
                      not args.challenge_red_reference,
                      'émission CPU distincte')
        split.require(shutil.disk_usage(args.emit_only.parent).free >= 512 * split.MIB, 'scratch insuffisant')
        emit(args.emit_only)
        return
    split.require(args.local_authorized and args.out is not None and args.host is not None,
                  'réservation explicite nécessaire')
    split.require(args.out.resolve().parent == HERE and not args.out.exists() and
                  args.host.name.endswith('-expanded-20261130'), 'dossiers de diagnostic distincts requis')
    split.require(not args.challenge_red_reference or args.out.name.startswith('challenge-'),
                  'nom distinct pour un challenge au témoin rouge')
    split.require(shutil.disk_usage('/dev/shm').free >= 1024 * split.MIB, 'scratch RAM insuffisant')
    split.attest(split.MODEL, split.MODEL_SHA)
    with split.gpu_lock(quiet=False), tempfile.TemporaryDirectory(dir='/dev/shm', prefix='kirari-gmfss-certificate-') as temp:
        counters = split.require_graphics_diagnostic()
        args.out.mkdir()
        split.dump(args.out / 'graphics.json', counters)
        calibrate(args.out.resolve(), args.host.resolve(), Path(temp), args.challenge_red_reference)


if __name__ == '__main__':
    main()
