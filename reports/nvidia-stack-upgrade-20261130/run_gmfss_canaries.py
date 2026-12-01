#!/usr/bin/env python3
"""Nouveaux mouvements pour les plans GMFSS déjà construits ; aucune construction ni chrono."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from gmfss_canary_source import ROLES, write_triplet


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CAMPAIGN = ROOT / 'build/chantier-nvidia'
UP = CAMPAIGN / 'upgrade-11.5-20261130'
PRIOR = Path('/tmp/kirari-gmfss-reuse-abba.KKBK3Q')
LEGACY = CAMPAIGN / 'qualification-cloud-module-2dd6daf-20261130'
RUNTIME = {'113': LEGACY / 'stage', '115': UP / 'runtime-exact'}
CAPTURE_RPATH = Path('/home/ta2b/ajp-sdk/tensorrt/lib/libnvinfer.so.11')
PAIR = PRIOR / 'modeles/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62-natif1-576x960-3a97c5c7739732c7.gmfsspair'
REFERENCE = PRIOR / 'cache/aji-v3-ecc934ab9fe847ecc2d89740bcbc1cb238a4e856d2772485258406d199a06c0a.engine'
MODULE = CAMPAIGN / 'release-stable-b64697c2/kirari_backend_tensorrt.so'
MODEL = Path('/tmp/kirari-gmfss-conv-cache-final-20261129/profil/.cache/kirari/modeles/gmfss_fortuna_union_fusion-1920x1152-t2-8b50ad681f7c32ec.onnx')
ORACLE = PRIOR / 'fusion_oracle.py'
COMPARE = PRIOR / 'fusion_compare.py'
BASE_OUTPUT = '1e7db161aaa5bc7a3ff985a80fc95d35ad5833016193674d1f778f712387e7f6'
CUDART = Path('/opt/cuda/lib64/libcudart.so.13')
PLAN_ROOTS = {'certified': 'gmfss-wheel-seeded-strict', 'stock': 'gmfss-wheel-fresh-stock-b',
              **{letter: f'gmfss-wheel-cold-avg32-{letter}' for letter in ('b', 'c', 'd')}}
FIXED = {
    PAIR: 'c5847604a2b3aad04e1a7a527e7ab77ec3f0e045a30c9672c2bbc172f04c1441',
    MODULE: 'e6ad794e696d33d5de452d0b80fb1dc18b0a6341aaac3c0047a120a56d968376',
    MODEL: '76b14e6b8fc49cc12b914f82bc8accfbc5ff0abc684b902ec056e762c1320f9e',
    ORACLE: 'a606bed59542e03a717ab770edd8fcd07ed899a03fdf972e8bad116efe9cb254',
    COMPARE: '71528d3d1b5bc9d4e925611625b9cd8785fbc1938997f38f96b6a6fb4934fdff',
    PRIOR / 'oracle/oracle.json': '40020180e00a5c93aa4bf31fcfe007a08a84b5293c780d63d67ac34334e45de6',
    CUDART: 'be114eaabb3f3251cf30b6e334be5e8c3cf1b12c0a11c17295a810dd83cc141a',
    PRIOR / 'gmfss_fusion_seed': '1ff3ab321a43db54ce54ca02900fb97d36b4f51815f0119269b69a32b9888c33',
    PRIOR / 'trt_fusion_run-113': '72755c44f02aac6534b065aebb8b477ab8dc0472c15932698b038bcdf118c1a5',
    PRIOR / 'trt_fusion_run-115': '4f7b4e955dabf29986abbfa9c13dd5640f5d6562658fa41c9a10c413f8dd6852',
}


def require(ok, error):
    if not ok:
        raise SystemExit(error)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_shas(path):
    return {Path(name): digest for digest, name in (line.split(maxsplit=1) for line in path.read_text().splitlines())}


def identities():
    checks = dict(FIXED)
    older = json.loads((LEGACY / 'stage-proof.json').read_text())
    checks.update({RUNTIME['113'] / name: item['sha256'] for name, item in older['vendor'].items()})
    # Le module de capture historique a un DT_RPATH, prioritaire sur LD_LIBRARY_PATH.
    # Seul ce module peut le charger, et seulement si les octets sont les mêmes que le stage.
    checks[CAPTURE_RPATH] = checks[RUNTIME['113'] / 'libnvinfer.so.11']
    checks.update(read_shas(UP / 'gmfss-wheel-fresh-stock-b/runtime.sha256'))
    cache = read_shas(CAMPAIGN / 'gmfss-reuse-abba-20261129/plans.sha256')
    require(REFERENCE in cache and all(path.parent == PRIOR / 'cache' and path.suffix == '.engine' for path in cache),
            'Plans 11.3 distincts du banc source')
    checks.update(cache)
    for label, directory in PLAN_ROOTS.items():
        source = UP / directory
        info = read_shas(source / ('diagnostic-parity/output.sha256' if label == 'b' else 'output.sha256'))
        checks[source / 'final.engine'] = info[source / 'final.engine']
    real = json.loads((PRIOR / 'oracle/oracle.json').read_text())
    require(real['model_sha256'] == FIXED[MODEL] and len(real['inputs']) == 9 and
            real['output']['sha256'] == '69742bfc1a3486dde0944d896c6c672a59000927f42f34f24b84c305132332ca',
            'Oracle historique inattendu')
    checks.update({PRIOR / 'fusion-inputs' / f'{name}.f16': item['sha256'] for name, item in real['inputs'].items()})
    for path, digest in checks.items():
        require(sha(path) == digest, f'Fichier ou empreinte différente : {path}')
    return checks, cache


def dump(path, contents):
    path.write_text(json.dumps(contents, indent=2) + '\n')


def run(out, label, command, runtime=None, allowed=(0,), deadline=120):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env.pop('LD_PRELOAD', None)
    if runtime:
        env.update(LD_LIBRARY_PATH=f'{RUNTIME[runtime]}:{CUDART.parent}', LD_DEBUG='libs',
                   LD_DEBUG_OUTPUT=str(out / f'{label}.loader'))
    cmd = list(map(str, command))
    dump(out / f'{label}.argv.json', cmd)
    with (out / f'{label}.log').open('wb') as stream:
        run = subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=deadline)
    (out / f'{label}.exit').write_text(f'{run.returncode}\n')
    require(run.returncode in allowed, f'{label} : sortie {run.returncode}')
    if runtime:
        expected = CAPTURE_RPATH if label == 'capture' and runtime == '113' else RUNTIME[runtime] / 'libnvinfer.so.11'
        matches = [Path(line.split('calling init:', 1)[1].strip())
                   for path in out.glob(f'{label}.loader.*') for line in path.read_text(errors='replace').splitlines()
                   if 'calling init:' in line and line.rstrip().endswith('/libnvinfer.so.11')]
        require(matches and all(expected == path for path in matches), f'{label} : runtime chargé {matches}, attendu {expected}')
        if expected == CAPTURE_RPATH:
            require(sha(expected) == sha(RUNTIME['113'] / 'libnvinfer.so.11'), f'{label} : octets du runtime 11.3 différents')


def infer(out, label, plan, inputs, result, runtime):
    run(out, label, [PRIOR / f'trt_fusion_run-{runtime}', plan, inputs, result, 0, 'stream'], runtime, deadline=60)


def campaign(out, roles, checks, cache, full_stress=False):
    require(out.parent == CAMPAIGN and re.fullmatch(r'gmfss-canaries-[A-Za-z0-9-]+', out.name), 'Dossier privé attendu')
    require(shutil.disk_usage('/dev/shm').free >= 1536 * 1024**2, 'Réserve RAM insuffisante')
    for prog in ('kirari', 'trtexec', 'nvcc', 'trt_fusion_run-', 'gmfss_fusion_se'):
        require(subprocess.run(['pgrep', '-x', prog], stdout=subprocess.DEVNULL).returncode == 1,
                f'Autre charge locale : {prog}')
    out.mkdir()
    dump(out / 'identities.json', {str(k): v for k, v in checks.items()})
    dump(out / 'comparison-policy.json', {'roles': roles, 'run_after_reference_rejection': full_stress})
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap,driver_version', '--format=csv,noheader'],
                                  text=True, timeout=10).strip()
    require(gpu.startswith('NVIDIA GeForce RTX 4070 Ti, 8.9,'), 'Périmètre matériel repris sur une autre carte')
    (out / 'device.txt').write_text(gpu + '\n')
    summaries = {}
    with tempfile.TemporaryDirectory(dir='/dev/shm', prefix='kirari-gmfss-canaries-') as path:
        work = Path(path)
        original = work / 'ref-real.f16'
        infer(out, 'attest-reference113', REFERENCE, PRIOR / 'fusion-inputs', original, '113')
        require(sha(original) == BASE_OUTPUT, 'Le plan 11.3 ne reproduit pas le résultat réel archivé')
        # Uniquement une copie privée de la semence cache ; le constructeur reste interdit par le banc.
        local_cache = work / 'cache'
        shutil.copytree(PRIOR / 'cache', local_cache)
        for role in roles:
            role_dir = out / role
            role_dir.mkdir()
            with tempfile.TemporaryDirectory(dir=work, prefix=f'{role}-') as child:
                temp = Path(child)
                images, inputs, oracle = temp / 'images', temp / 'inputs', temp / 'oracle'
                dump(role_dir / 'source.json', write_triplet(images, role))
                # Le binaire de capture crée lui-même ce dossier et refuse toute réutilisation.
                run(role_dir, 'capture', [PRIOR / 'gmfss_fusion_seed', MODULE, local_cache, PAIR, checks[PAIR],
                                         *(images / f'{s}.f16' for s in ('A', 'B', 'C')), 0, inputs], '113')
                require(all(sha(local_cache / p.name) == digest for p, digest in cache.items()),
                        'Le cache de paire a changé')
                run(role_dir, 'oracle', [sys.executable, '-B', ORACLE, '--model', MODEL, '--inputs', inputs,
                                        '--out', oracle, '--fp32-tools', ROOT / 'tools/bench/qualite', '--threads', 3], deadline=300)
                shutil.copy2(oracle / 'oracle.json', role_dir / 'oracle.json')
                ref = temp / 'ref.f16'
                infer(role_dir, 'ref113', REFERENCE, inputs, ref, '113')
                data = {}
                for label, plan in [('reference', None), *PLAN_ROOTS.items()]:
                    # Le binaire d'inférence refuse tout écrasement, même dans ce scratch privé.
                    trial = temp / f'variant-{label}.f16'
                    if plan:
                        infer(role_dir, f'infer-{label}', UP / plan / 'final.engine', inputs, trial, '115')
                    else:
                        trial = ref
                    score = role_dir / f'{label}.json'
                    run(role_dir, f'compare-{label}', [sys.executable, '-B', COMPARE, '--oracle', oracle / 'out.f32',
                                                    '--baseline', ref, '--candidate', trial, '--out', score], allowed=(0, 1, 2))
                    record = json.loads(score.read_text())
                    data[label] = {'valid': record['valid'], **record['candidate']}
                    if label == 'reference' and not record['valid'] and not full_stress:
                        # Une mire qui rejette déjà le témoin ne peut pas décider de la migration.
                        break
                summaries[role] = data
                dump(out / 'summary.json', summaries)
    print(json.dumps({r: {k: v['valid'] for k, v in d.items()} for r, d in summaries.items()}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--local-authorized', action='store_true')
    p.add_argument('--role', choices=ROLES, action='append')
    p.add_argument('--full-stress', action='store_true', help='mesurer les variantes même si la mire rejette déjà le témoin')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    if args.preflight:
        ids, cache = identities()
        print(f'{len(ids)} SHA vérifiés, {len(cache)} plans de semence ; aucun GPU lancé.')
        return
    require(args.local_authorized and args.out, 'Autorisation GPU et dossier requis')
    roles = tuple(args.role or ROLES)
    require(len(set(roles)) == len(roles), 'Rôles redondants')
    with open('/run/user/1000/kirari-banc-zml-1000.lock', 'rb') as first, (CAMPAIGN / 'rtx.lock').open('rb') as second:
        for lock in (first, second):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ids, cache = identities()
        campaign(args.out.resolve(), roles, ids, cache, full_stress=args.full_stress)


if __name__ == '__main__':
    main()
