"""Rebuild B with an authenticated private 11.5 seed; no fallback to a new timing search."""
import argparse
from pathlib import Path
import shutil
import tomllib

import qualify as q

UPGRADE = q.ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
B = UPGRADE / 'drba4k-raw-compact-wheel-b'
LOCK = UPGRADE / 'src/tools/release/nvidia-vendor/tensorrt-linux-x64.lock'
LOCK_SHA = 'ba55be0fefb0ed27eb4268f5b75a80e0bd4c7401edd481f6db115d276c2dd95e'
BUILDER_SHA = 'af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85'
SEED_SHA = '3d5fe8181783d7651e8b315f56bba6caac1ee782af237eff6a8dacaff8d59d0d'
PLAN_SHA = '1bcbd12b5efb0be2e2d095f8ee02a5107662f37986d08c0d961edaf7bf1765fe'
BUILDER_REPORT = '3385c8f73562fbda17cc5758b1d808f1259d294e33b3099f7a6ed86e16306cdd'
RUNTIME_REPORT = '8e051b8d6d48526cf4b48e154a2a63df5e74830c0a8666e7e964f2eab6563af9'
OUTPUTS = {'real': '7dbb4dc689a731d643794887848886ba4007cf903a186816559e54d94e9d44ab',
           'synth-0': 'a226f0257319ed85f0c899b5a5e62cae2bb16844ec065dd3746234928f555960',
           'synth-1': '2a78ff7f110ceccee4bb7c145efe16e043505e994aab79d77c73ce63d16aa32b'}


def verify_reference(args):
    q.verify(LOCK, LOCK_SHA)
    entries = tomllib.loads(LOCK.read_text())['vendor_file']
    selected = {e['name']: e for e in entries if e.get('arch', '') in ('', 'sm89')}
    q.require(len(selected) == 8, 'inventaire du runtime exact incomplet')
    q.require(args.trtexec.parent == args.runtime_dir and args.builder_sha == BUILDER_SHA,
              'constructeur brut 11.5 inattendu')
    for name, entry in selected.items():
        path = args.runtime_dir / name
        q.require(path.stat().st_size == entry['size'], f'taille inattendue : {name}')
        q.verify(path, entry['sha256'])
    q.verify(args.model, q.MODEL_SHA)
    q.verify(B / 'build-proof.json', '4c1cace385f8edd8583cd05b90eded1a523633a8c803362adfdce9f631405b4f')
    q.verify(B / 'numerical-proof.json', '0431e8a7da9bd0a8329baef49c9c28bdc044ac956f5d69acee09cef2ff174a8b')
    q.verify(B / 'candidate.engine', PLAN_SHA)
    q.verify(B / 'timing.cache', SEED_SHA)
    q.verify(B / 'serialize.layers.json', BUILDER_REPORT)
    q.verify(B / 'runtime-inspector.log', RUNTIME_REPORT)
    proof = q.read_json(B / 'numerical-proof.json')
    q.require(proof['all_eligible'] and proof['plan_sha256'] == PLAN_SHA and
              {c['name']: c['output_sha256'] for c in proof['cases'] if c['eligible']} == OUTPUTS,
              'preuve numérique B inexacte')


def build(args):
    args.work.mkdir(parents=True)  # neuf, copie du seed jamais lien dur ni même cache
    timing = args.work / 'timing.cache'
    shutil.copyfile(B / 'timing.cache', timing)
    q.verify(timing, SEED_SHA)
    q.require(not timing.samefile(B / 'timing.cache'), 'seed partagé avec la référence')
    plan = args.work / 'candidate.engine'
    pre, final = args.work / 'prewarm.layers.json', args.work / 'serialize.layers.json'
    standard = [f'--onnx={args.model}', f'--device={args.device}', '--stronglyTyped', '--skipInference',
                '--builderOptimizationLevel=3', '--tilingOptimizationLevel=0', '--profilingVerbosity=detailed',
                '--errorOnTimingCacheMiss', f'--timingCacheFile={timing}']
    q.trtexec_pass(args, [str(args.trtexec), *standard, f'--exportLayerInfo={pre}'], args.work,
                   'prewarm', limited=True)
    q.require(not plan.exists() and timing.stat().st_size > 0, 'préchauffage invalide')
    seed_after_prewarm = q.sha(timing)
    q.trtexec_pass(args, [str(args.trtexec), *standard, f'--saveEngine={plan}', f'--exportLayerInfo={final}'],
                   args.work, 'serialize', limited=True)
    for label in ('prewarm', 'serialize'):
        q.require('errorOnTimingCacheMiss: Enabled' in (args.work / f'{label}.log').read_text(),
                  f'garde stricte de cache non effective : {label}')
    q.require(plan.is_file() and 0 < plan.stat().st_size <= 24_000_000, 'plan compact hors borne')
    q.verify(pre, BUILDER_REPORT)
    q.verify(final, BUILDER_REPORT)
    inspector = q.run(args, [str(args.inspector), str(plan)], args.work, 'runtime-inspector')
    q.verify(inspector, RUNTIME_REPORT)
    q.verify(B / 'timing.cache', SEED_SHA)
    q.write_json(args.work / 'build-proof.json', {'plan_sha256': q.sha(plan), 'plan_bytes': plan.stat().st_size,
        'model_sha256': q.MODEL_SHA, 'trtexec_sha256': BUILDER_SHA, 'builder_report_sha256': BUILDER_REPORT,
        'runtime_report_sha256': RUNTIME_REPORT, 'runtime_dir': str(args.runtime_dir), 'timing_sha256': q.sha(timing),
        'seed_sha256': SEED_SHA, 'seed_after_prewarm': seed_after_prewarm, 'layers': 143,
        'candidate': 'not yet qualified; strict timing-cache replay of reference B'})


def qualify(args):
    proof = q.read_json(args.work / 'build-proof.json')
    q.require(proof['seed_sha256'] == SEED_SHA and proof['runtime_report_sha256'] == RUNTIME_REPORT and
              proof['builder_report_sha256'] == BUILDER_REPORT, 'prépreuve strict seed B absente')
    q.verify(args.work / 'timing.cache', proof['timing_sha256'])
    q.verify(args.work / 'runtime-inspector.log', RUNTIME_REPORT)
    q.qualify(args)  # L'oracle CPU historique reste obligatoire, même si les sorties B coïncident.
    result = q.read_json(args.work / 'numerical-proof.json')
    hashes = {c['name']: c['output_sha256'] for c in result['cases'] if c['eligible']}
    exact = result['all_eligible'] and hashes == OUTPUTS
    q.verify(B / 'timing.cache', SEED_SHA)
    q.write_json(args.work / 'seed-exact-proof.json', {'seed_sha256': SEED_SHA, 'runtime_inspector': RUNTIME_REPORT,
        'plan_sha256': proof['plan_sha256'], 'all_eligible': result['all_eligible'], 'exact_B_outputs': exact,
        'outputs': hashes, 'expected_B_outputs': OUTPUTS, 'promotion': 'performance et intégration restantes'})
    q.require(exact, 'les trois sorties du plan reconstruit diffèrent de B')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['verify', 'build', 'qualify'])
    p.add_argument('--trtexec', required=True, type=lambda x: Path(x).absolute())
    for name in ('runtime-dir', 'model', 'work', 'inspector', 'mire'):
        p.add_argument('--' + name, required=True, type=lambda x: Path(x).resolve())
    p.add_argument('--builder-sha', default=BUILDER_SHA)
    p.add_argument('--device', type=int, default=0)
    args = p.parse_args()
    q.require(args.device == 0, 'inspecteur utilise GPU ordinaire 0')
    verify_reference(args)
    if args.phase == 'verify':
        print('seed B, trois preuves, rapport et huit membres runtime exacts authentifiés; aucun GPU')
    elif args.phase == 'build':
        build(args)
    else:
        qualify(args)


if __name__ == '__main__':
    main()
