"""Prévol CPU et comparaison des quatre verdicts ABBA sur des entrées hors réglage."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0, str(LAB))
from build_probe import ROOT, UP, require, sha  # noqa: E402
from run_probe import verdict_path  # noqa: E402

STAGE = LAB / 'rc11-shortlist-v2/stage'
MODULE = STAGE / 'kirari_backend_tensorrt.so'
PROBE = HERE / 'probe'
SEED = UP / 'combined-11.5'
CACHE = SEED / 'profil/.cache/kirari'
FIXTURES = UP / 'portable-combined-qualification-v2/fixtures'
SCENES = {'stress1080': 'c084500234562322487ead3d84810971606fc297d958b007d527bc0ae251e008',
          'nia1080': '31d9093da3c9696c53942f65540cea85e937ea83070bba6bb087874a48607cc7'}
ARMS = {'a1': (2, 0), 'b1': (1, 1), 'b2': (1, 1), 'a2': (2, 1)}
GPU = 'GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31'
DRIVER = '620.70.06'
HEIGHT, WIDTH = 1088, 1920
PLAN_NAMES = re.compile(r'moteur en cache (aji-v3-[0-9a-f]{64}\.engine)')


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def preflight():
    receipt = load(STAGE.parent / 'receipt.json')
    require(sha(MODULE) == receipt['sha256'][f'stage/{MODULE.name}'], 'module shortlist v2 inattendu')
    stage_proof = load(UP / 'cert-exact-stage/stage-proof.json')
    for name, metadata in stage_proof['vendor'].items():
        require(sha(STAGE / name) == metadata['sha256'], f'bibliothèque NVIDIA différente : {name}')
    require(sha(STAGE / 'models/rife/rife_v4.25.onnx') == stage_proof['models']['rife/rife_v4.25.onnx'],
            'poids source RIFE différents')
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'LD_LIBRARY_PATH': str(STAGE)}
    env.pop('LD_PRELOAD', None)
    abi = subprocess.check_output([PROBE, MODULE, '--abi'], env=env, text=True, timeout=15).strip()
    plan_hashes = load(SEED / 'warm.command.json')['cache_before']
    plan_names = None
    weights = None
    verdicts = {}
    for label, (option, staged) in ARMS.items():
        evidence = LAB / f'trace-shortlist-abba-v1-{label}'
        summary = load(evidence / 'summary.json')
        diagnostics = load(evidence / 'diagnostic.json')['runs']
        require(len(diagnostics) == 1 and summary['native_retained'] is True, f'ABBA incomplet : {label}')
        diag = diagnostics[0]
        observed = diag['verdict_identity']
        require(observed.endswith('|shortlist-v1') == label.startswith('b'), f'mode identité : {label}')
        verdict = evidence / 'verdict.txt'
        digest = sha(verdict)
        verdict_name = Path(verdict_path(observed)).name
        require(summary['verdict'] == {f'engines/{verdict_name}': digest}, f'verdict différent : {label}')
        text = verdict.read_text().splitlines()
        require(text[1] == f'options 4 0 0 0 {option} 1' and text[2] == 'fused_end 1' and
                text[4:7] == ['apart -', f'staged {staged}', 'tuned 171'], f'route différente : {label}')
        log = evidence / 'open.log'
        require(sha(log) == summary['log_sha256'], f'journal ABBA différent : {label}')
        plans = set(PLAN_NAMES.findall('\n'.join(row for row in log.read_text().splitlines() if
                                               'rife_v4.25-fusion3-1088x1920-' in row)))
        require(len(plans) == 6 and (plan_names is None or plans == plan_names), f'plans différents : {label}')
        plan_names = plans
        require(len(diag['piece_sha256']) == 6 and (weights is None or weights == diag['piece_sha256']),
                f'poids dérivés différents : {label}')
        weights = diag['piece_sha256']
        verdicts[label] = {'source': str(verdict), 'name': verdict_name, 'sha256': digest, 'staged': staged,
                           'block3_option': option}
    plans, attestations = {}, {}
    for name in sorted(plan_names):
        plan = CACHE / 'engines' / name
        digest = sha(plan)
        sidecar = plan.with_suffix('.engine.sha256')
        require(digest == plan_hashes[name] and sidecar.read_text().split()[:2] == [digest, str(plan.stat().st_size)],
                f'plan non authentifié : {name}')
        plans[name] = digest
        attestations[sidecar.name] = sha(sidecar)
    prefix = 'rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-'
    manifest = CACHE / 'modeles' / f'{prefix}motion.rifefused'
    piece_names = [prefix + f'{part}.onnx' for part in ('encode', *(f'bloc{i}' for i in range(5)))]
    require([sha(manifest.parent / name) for name in piece_names] == weights, 'manifeste et morceaux différents')
    fixtures = {}
    for scene, digest in SCENES.items():
        path = FIXTURES / f'{scene}.f16'
        require(sha(path) == digest and path.stat().st_size == 11 * HEIGHT * WIDTH * 2, f'entrée différente : {scene}')
        tensor = np.memmap(path, dtype='<f2', mode='r', shape=(11, HEIGHT, WIDTH))
        require(np.isfinite(tensor).all() and np.all(tensor[6] == 0.5), f'instant ou valeurs invalides : {scene}')
        fixtures[scene] = {'path': str(path), 'sha256': digest, 't': 0.5}
    return {'abi': abi, 'module_sha256': sha(MODULE), 'probe_sha256': sha(PROBE), 'plans': plans,
            'attestations': attestations, 'pieces': weights,
            'verdicts': verdicts, 'manifest': {'path': str(manifest), 'sha256': sha(manifest)}, 'fixtures': fixtures}


def metrics(left, right):
    rows = {}
    for i, name in enumerate(('flow_ax', 'flow_ay', 'flow_bx', 'flow_by', 'mask')):
        a, b = left[i].astype(np.float32), right[i].astype(np.float32)
        error = np.abs(a - b)
        diff = np.unravel_index(error.argmax(), error.shape)
        rmse = math.sqrt(float(np.mean(np.square(error), dtype=np.float64)))
        peak = 1.0 if i == 4 else float(np.max(np.abs(b)))
        rows[name] = {'rmse': rmse, 'p99': float(np.quantile(error, 0.99)),
                      'p999': float(np.quantile(error, 0.999)), 'max': float(error[diff]),
                      'max_yx': [int(x) for x in diff], 'reference_peak': peak,
                      'changed_f16_words': int(np.count_nonzero(left[i].view('<u2') != right[i].view('<u2'))),
                      'psnr_db': 20.0 * math.log10(peak / rmse) if rmse > 0 and peak > 0 else None}
        if i == 4:
            rows[name]['crossings_at_half'] = int(np.count_nonzero((a >= 0.5) != (b >= 0.5)))
    return rows


def replay(out, evidence, scene, *, desktop_diagnostic=False, oracle_dir=None, driver=DRIVER):
    require(out.parent == HERE and out.name.startswith('gpu-') and not out.exists(), 'sortie privée neuve requise')
    scenes = [scene] if scene else list(SCENES)
    oracle = None
    if oracle_dir is not None:
        import physical_oracle

        oracle = physical_oracle.attest(oracle_dir, scenes, evidence['fixtures'])
    base_env = {**os.environ, 'CUDA_VISIBLE_DEVICES': GPU, 'LD_LIBRARY_PATH': str(STAGE),
                'KIRARI_AB_RIFE_D1_CRD': '0', 'KIRARI_AB_RIFE425_TRACE_TILES': '1'}
    base_env.pop('LD_PRELOAD', None)
    with ExitStack() as stack:
        for path in (Path('/run/user/1000/kirari-banc-zml-1000.lock'), ROOT / 'build/chantier-nvidia/rtx.lock'):
            lock = stack.enter_context(path.open('rb'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        query = ['nvidia-smi', '-i', GPU, '--format=csv,noheader,nounits']
        identity = subprocess.check_output([*query, '--query-gpu=uuid,name,driver_version'], text=True).strip()
        require(identity.split(', ') == [GPU, 'NVIDIA GeForce RTX 4070 Ti', driver], 'RTX ou pilote différent')
        compute = subprocess.check_output([*query, '--query-compute-apps=process_name'], text=True).splitlines()
        require(not compute or (desktop_diagnostic and all(name == '/usr/bin/kwin_wayland' for name in compute)),
                'contexte CUDA actif')
        require(shutil.disk_usage('/tmp').free >= 120 * 1024**2, 'stockage temporaire insuffisant')
        out.mkdir()
        save(out / 'preflight.json', {**evidence, 'gpu': identity, 'compute_before': compute,
                                      'desktop_diagnostic': desktop_diagnostic, 'physical_oracle': oracle})
        with tempfile.TemporaryDirectory(prefix='rife-replay-cache.', dir=out) as cache_temp, \
             tempfile.TemporaryDirectory(prefix='rife-replay-raw.', dir='/tmp') as raw_temp:
            cache, raw = Path(cache_temp), Path(raw_temp)
            for name in evidence['plans']:
                for suffix in ('', '.sha256'):
                    file = CACHE / 'engines' / (name + suffix)
                    subprocess.run(['cp', '--reflink=always', '--preserve=timestamps',
                                    file, cache / file.name], check=True)
            for case in scenes:
                captures = {}
                pass_files = {}
                for arm in (*ARMS, 'trt'):
                    native = arm != 'trt'
                    env = {**base_env, 'KIRARI_AB_RIFE425_SHORTLIST': '1' if arm.startswith('b') else '0'}
                    for stale in cache.glob('rife-natif-*.verdict'):
                        stale.unlink()
                    if native:
                        expected = evidence['verdicts'][arm]
                        verdict = cache / expected['name']
                        shutil.copyfile(expected['source'], verdict)
                        require(sha(verdict) == expected['sha256'], f'verdict injecté différent : {arm}')
                    result = raw / f'{arm}.f16'
                    args = [PROBE, MODULE, 'native' if native else 'trt', cache,
                            evidence['manifest']['path'], evidence['manifest']['sha256'],
                            evidence['fixtures'][case]['path'], result]
                    log_file = out / f'{case}-{arm}.log'
                    with log_file.open('wb') as log:
                        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, env=env, check=True, timeout=60)
                    log = log_file.read_text()
                    require('plans en cache uniquement, constructeur désactivé' in log and
                            set(PLAN_NAMES.findall(log)) == set(evidence['plans']) and 'KR425\tbegin' not in log and
                            'RIFE fusionné chargé : 1920×1088, 5 blocs, sortie flot et masque' in log,
                            f'plans ou route différents : {case}/{arm}')
                    resumed = 'RIFE natif repris du verdict gardé (1920×1088' in log
                    require(resumed == native, f'verdict non repris : {case}/{arm}')
                    if native:
                        head = 'f16 et tête f32' if expected['block3_option'] == 2 else 'f16'
                        glue = '16 × 4' if expected['staged'] else '32 × 4 ou à part'
                        require(f'bloc 3 {head}, bloc 4 f16, fin fondue' in log and
                                f'RIFE natif : 171 formes gardées, colle {glue}' in log,
                                f'configuration du verdict différente : {case}/{arm}')
                        require(sha(verdict) == expected['sha256'], f'verdict changé : {case}/{arm}')
                    require(result.stat().st_size == 5 * HEIGHT * WIDTH * 2, f'tenseur tronqué : {case}/{arm}')
                    capture = np.memmap(result, dtype='<f2', mode='r', shape=(5, HEIGHT, WIDTH))
                    require(np.isfinite(capture).all() and np.all((capture[4] >= 0) & (capture[4] <= 1)),
                            f'NaN/Inf ou masque hors plage : {case}/{arm}')
                    captures[arm] = capture
                    pass_files[arm] = {'output_sha256': sha(result), 'log_sha256': sha(log_file)}
                pairs = [('b1', 'a1'), ('b2', 'a2'), ('a2', 'a1'), ('b2', 'b1'), *((a, 'trt') for a in ARMS)]
                compare = {f'{a}_vs_{b}': metrics(captures[a], captures[b]) for a, b in pairs}
                save(out / f'{case}.json', {'capture': pass_files, 'comparisons': compare})
                if oracle is not None:
                    images = physical_oracle.compare(case, evidence['fixtures'][case], captures, oracle[case])
                    save(out / f'{case}-physical.json', images)
                print(f'{case} : cinq sorties flot/masque finies, huit comparaisons', flush=True)
                captures.clear()
                for file in raw.glob('*.f16'):
                    file.unlink()
            require({p.name: sha(p) for p in cache.glob('*.engine')} == evidence['plans'], 'plans modifiés')
            require({p.name: sha(p) for p in cache.glob('*.engine.sha256')} == evidence['attestations'],
                    'attestations modifiées')
        require(sha(MODULE) == evidence['module_sha256'], 'module modifié pendant le rejeu')
        save(out / 'summary.json', {'cases': scenes, 'gpu': identity, 'physical_oracle': oracle is not None})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', metavar='SORTIE', type=Path)
    parser.add_argument('--scene', choices=SCENES)
    parser.add_argument('--oracle', type=Path, help='références FP32 préparées par physical_oracle.py')
    parser.add_argument('--driver', default=DRIVER, help='pilote NVIDIA exact attendu pour ce nouveau rejeu')
    parser.add_argument('--desktop-diagnostic', action='store_true',
                        help='autorise uniquement KWin pour la comparaison numérique')
    args = parser.parse_args()
    proof = preflight()
    if args.gpu:
        replay(args.gpu.resolve(), proof, args.scene, desktop_diagnostic=args.desktop_diagnostic,
               oracle_dir=args.oracle.resolve() if args.oracle else None, driver=args.driver)
    else:
        if args.oracle:
            import physical_oracle

            proof['physical_oracle'] = physical_oracle.attest(args.oracle.resolve(), [args.scene] if args.scene else
                                                              list(SCENES), proof['fixtures'])
        print(json.dumps({**proof, 'gpu': False}, indent=2, ensure_ascii=False))
