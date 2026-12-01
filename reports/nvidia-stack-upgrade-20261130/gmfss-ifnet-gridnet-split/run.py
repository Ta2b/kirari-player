#!/usr/bin/env python3
"""Sonde IFNet TRT 11.5 + GridNet CUDA fixe, sans plan fusion ni semence."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CAMPAIGN = ROOT / 'build/chantier-nvidia'
UP = CAMPAIGN / 'upgrade-11.5-20261130'
RUNTIME = UP / 'runtime-exact'
PRIOR = Path('/tmp/kirari-gmfss-reuse-abba.KKBK3Q')
MODEL = Path('/tmp/kirari-gmfss-conv-cache-final-20261129/profil/.cache/kirari/modeles/'
             'gmfss_fortuna_union_fusion-1920x1152-t2-8b50ad681f7c32ec.onnx')
MODEL_SHA = '76b14e6b8fc49cc12b914f82bc8accfbc5ff0abc684b902ec056e762c1320f9e'
COMPARE = PRIOR / 'fusion_compare.py'
COMPARE_SHA = '71528d3d1b5bc9d4e925611625b9cd8785fbc1938997f38f96b6a6fb4934fdff'
BASE_SHA = '1e7db161aaa5bc7a3ff985a80fc95d35ad5833016193674d1f778f712387e7f6'
REFERENCE113_SHA = 'f5668ea49c3885d28d13abc8ede93bc3d493490efffb7465edcf79615592776b'
IFNET_SHA = '10889bcf408bb272864eb331d93702fe443b36020b192798be219d33f7c59d2a'
IFNET_BYTES = 10736271
SECOND_SOURCE_SHA = '00fc7e6ebbc4c45394b5d57b6937295fa51e68b44b087a75aae2e0be71bd050a'
SECOND_FIRST, SECOND_PTS = 18, [751, 792, 834]
SECOND_FRAME_SHAS = ['420ab0e755d5dc16486b3a14630cee7121b7ee7c40f7551de3ec5470b3b13814',
                     'f95b3ed5ec525a09140a4c733c741cceca9bc4005aa905c1111d1b2946000486',
                     '6db171756606290f0c66d47562431ed3ffb798a57bd46896c6d9b2e39754feaf']
CUDART = Path('/opt/cuda/lib64/libcudart.so.13')
MID = '/ifnet/Add_16_output_0'
SHAPES = {'half0': (1, 3, 576, 960), 'half1': (1, 3, 576, 960), 'time': (1, 1, 1, 1),
          **{f'warped{s}_{i}': (1, c, h, w) for s in range(2) for i, (c, h, w) in enumerate(
              ((67, 576, 960), (128, 288, 480), (192, 144, 240)), 1)}}
OUT_SHAPE = (1, 3, 1152, 1920)
MIB = 1024**2


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def attest(path, digest, size=None):
    require(path.is_file() and (size is None or path.stat().st_size == size) and sha(path) == digest,
            f'empreinte ou taille différente : {path}')


def dump(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')


def validate_fixture(inputs, oracle, baseline, baseline_sha):
    receipt = json.loads((oracle / 'oracle.json').read_text())
    require(receipt['model_sha256'] == MODEL_SHA and receipt['providers'] == ['CPUExecutionProvider'],
            'oracle indépendant ou graphe inattendu')
    require(receipt['inputs'].keys() == SHAPES.keys(), 'le contrat doit contenir les neuf noms fixes')
    for name, shape in SHAPES.items():
        item = receipt['inputs'][name]
        require(tuple(item['shape']) == shape, f'forme différente : {name}')
        attest(inputs / f'{name}.f16', item['sha256'], 2 * math.prod(shape))
    item = receipt['output']
    require(tuple(item['shape']) == OUT_SHAPE and item['dtype'] == 'float32', 'forme/type de l’oracle')
    attest(oracle / 'out.f32', item['sha256'], 4 * math.prod(OUT_SHAPE))
    attest(baseline, baseline_sha, 2 * math.prod(OUT_SHAPE))
    return receipt


def baseline_fixture():
    inputs, oracle = PRIOR / 'fusion-inputs', PRIOR / 'oracle'
    attest(oracle / 'oracle.json', '40020180e00a5c93aa4bf31fcfe007a08a84b5293c780d63d67ac34334e45de6')
    return inputs, oracle, oracle / 'out-trt113.f16', BASE_SHA


def second_fixture(path):
    meta = json.loads((path / 'reference113.json').read_text())
    inputs = json.loads((path / 'images/inputs.json').read_text())
    require(meta['reference113'] == REFERENCE113_SHA and
            inputs['first'] == SECOND_FIRST and inputs['source_sha256'] == SECOND_SOURCE_SHA and
            [frame['pts'] for frame in inputs['frames']] == SECOND_PTS and
            [frame['sha256'] for frame in inputs['frames']] == SECOND_FRAME_SHAS and
            meta['source_receipt_sha256'] == sha(path / 'images/inputs.json') and
            meta['oracle_receipt_sha256'] == sha(path / 'oracle/oracle.json'), 'seconde paire non attestée')
    return path / 'inputs', path / 'oracle', path / 'reference113.f16', meta['output_sha256']


def idle_counters(pmon, summary):
    """Télémetrie bruitée ou inconnue = essai reporté, jamais une charge zéro supposée."""
    aggregate = [field.strip() for field in summary.strip().split(',')]
    if len(aggregate) != 3 or not all(field.isdecimal() for field in aggregate):
        return False
    sm, dec, enc = map(int, aggregate)
    if sm > 10 or dec or enc:
        return False
    samples = 0
    for line in pmon.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith('#'):
            continue
        if len(fields) < 7 or not fields[0].isdecimal():
            return False
        this_sm, this_enc, this_dec = fields[3], fields[5], fields[6]
        if not all(field == '-' or field.isdecimal() for field in (this_sm, this_enc, this_dec)):
            return False
        if int(this_sm.replace('-', '0')) > 10 or int(this_enc.replace('-', '0')) or int(this_dec.replace('-', '0')):
            return False
        samples += 1
    return samples > 0


def require_idle():
    env = {**os.environ, 'LC_ALL': 'C'}
    pmon = subprocess.check_output(['nvidia-smi', 'pmon', '-s', 'u', '-d', '1', '-c', '3'],
                                   timeout=6, text=True, env=env)
    summary = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,utilization.decoder,utilization.encoder',
                                      '--format=csv,noheader,nounits'], timeout=4, text=True, env=env)
    # Ne pas journaliser les lignes de commande que pmon peut rapporter.
    require(idle_counters(pmon, summary), 'RTX occupée ou télémétrie incomplète ; aucun essai lancé')


def graphics_diagnostic_counters(pmon, summary):
    """Un démarrage utilisateur sous bureau actif ; ne vaut jamais un banc contrôlé."""
    aggregate = [field.strip() for field in summary.strip().split(',')]
    if len(aggregate) != 3 or not all(field.isdecimal() for field in aggregate):
        return None
    sm, dec, enc = map(int, aggregate)
    if sm > 45 or dec or enc:
        return None
    samples = []
    graphics = {'kwin_wayland', 'plasmashell', 'polkit-kde-auth', 'Xwayland', 'Code', 'Codex'}
    for line in pmon.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith('#'):
            continue
        if len(fields) < 10 or not fields[0].isdecimal() or fields[2] not in ('G', 'C+G') or fields[9] not in graphics:
            return None
        this_sm, this_enc, this_dec = fields[3], fields[5], fields[6]
        if not all(field == '-' or field.isdecimal() for field in (this_sm, this_enc, this_dec)):
            return None
        counters = [int(field.replace('-', '0')) for field in (this_sm, this_enc, this_dec)]
        if counters[0] > 45 or counters[1] or counters[2]:
            return None
        samples.append(counters)
    if not samples:
        return None
    return {'aggregate_sm_pct': sm, 'graphics_peak_sm_pct': max(x[0] for x in samples),
            'samples': len(samples), 'decode_pct': dec, 'encode_pct': enc}


def require_graphics_diagnostic():
    env = {**os.environ, 'LC_ALL': 'C'}
    pmon = subprocess.check_output(['nvidia-smi', 'pmon', '-s', 'u', '-d', '1', '-c', '3'],
                                   timeout=6, text=True, env=env)
    summary = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,utilization.decoder,utilization.encoder',
                                      '--format=csv,noheader,nounits'], timeout=4, text=True, env=env)
    counters = graphics_diagnostic_counters(pmon, summary)
    require(counters is not None, 'charge autre que le bureau admissible au diagnostic ; essai refusé')
    return counters


@contextmanager
def gpu_lock(*, quiet=True):
    with open('/run/user/1000/kirari-banc-zml-1000.lock', 'rb') as first, (CAMPAIGN / 'rtx.lock').open('rb') as second:
        for lock in (first, second):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ('kirari', 'trtexec', 'nvcc', 'run-split', 'gmfss_fusion_se', 'trt_fusion_run-'):
            probe = subprocess.run(['pgrep', '-x', name], stdout=subprocess.DEVNULL, check=False)
            require(probe.returncode == 1, f'charge GPU détectée : {name}')
        if quiet:
            require_idle()
        yield


def limit_file(max_mib=64):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (max_mib * MIB, max_mib * MIB))


def run(out, label, args, seconds=60, exact_runtime=False, max_mib=64):
    cmd = list(map(str, args))
    dump(out / f'{label}.argv.json', cmd)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    for name in ('LD_PRELOAD', 'LD_AUDIT', 'LD_DEBUG', 'LD_DEBUG_OUTPUT'):
        env.pop(name, None)
    if exact_runtime:
        env.update(LD_LIBRARY_PATH=f'{RUNTIME}:{CUDART.parent}', CUDA_VISIBLE_DEVICES='0',
                   LD_DEBUG='libs', LD_DEBUG_OUTPUT=str(out / f'{label}.loader'),
                   CUDA_CACHE_DISABLE='1', HOME=str(out), XDG_CACHE_HOME=str(out))
    with (out / f'{label}.log').open('xb') as log:
        try:
            proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=seconds,
                                  check=False, preexec_fn=lambda: limit_file(max_mib))
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124
    (out / f'{label}.exit').write_text(f'{rc}\n')
    require(rc == 0, f'{label} refusé, exit {rc} (preuves : {out})')
    if exact_runtime:
        loads = [line.split('calling init:', 1)[1].strip() for path in out.glob(f'{label}.loader.*')
                 for line in path.read_text(errors='replace').splitlines() if 'calling init:' in line]
        trt = [Path(path) for path in loads if path.endswith('/libnvinfer.so.11')]
        require(trt == [RUNTIME / 'libnvinfer.so.11'], f'{label} runtime chargé inattendu : {trt}')


def inspect_files(builder, actual):
    left, right = (json.loads(p.read_text()) for p in (builder, actual))
    unknown = 'Format not available due to dynamic shapes'
    layers, runtime_layers = left['Layers'], right['Layers']
    require(layers and len(layers) == len(runtime_layers), 'Inspector : nombre de couches divergent')
    require(left.get('I/O Tensors') == right.get('I/O Tensors') and
            left.get('Engine Metadata') == right.get('Engine Metadata'), 'Inspector : contrat ou moteur différent')
    unresolved = 0
    for a, b in zip(layers, runtime_layers):
        require(all(a.get(k) == b.get(k) for k in ('Name', 'LayerType', 'TacticValue')),
                'Inspector : tactiques build/désérialisation divergentes')
        for key in ('Inputs', 'Outputs'):
            aa, bb = a.get(key, []), b.get(key, [])
            require(len(aa) == len(bb), 'Inspector : nombre de tenseurs différent')
            for u, v in zip(aa, bb):
                require({k: x for k, x in u.items() if k != 'Format'} ==
                        {k: x for k, x in v.items() if k != 'Format'}, 'Inspector : tenseur différent')
                f, g = u.get('Format'), v.get('Format')
                require(isinstance(g, str) and g and g != unknown, 'Inspector : format contextuel absent')
                require(f == g or f == unknown, 'Inspector : format réel divergent')
                unresolved += f == unknown
    require(not any('fusionnet' in row['Name'].lower() or 'residual_model' in row['Name'].lower() for row in layers),
            'Inspector : couche GridNet inattendue dans le plan IFNet')
    return {'layers': len(layers), 'reformats': sum('reformat' in row['LayerType'].lower() for row in layers),
            'builder_unknown_formats_resolved_by_context': unresolved,
            'builder_sha256': sha(builder), 'runtime_sha256': sha(actual)}


def compare(out, label, fixture, candidate):
    _, oracle, reference, _ = fixture
    result = out / f'{label}.json'
    run(out, label, [sys.executable, '-B', COMPARE, '--oracle', oracle / 'out.f32', '--baseline', reference,
                     '--candidate', candidate, '--out', result], seconds=30)
    require(json.loads(result.read_text())['valid'], f'{label} : sortie non admissible')


def runtime_identity():
    proof = UP / 'gmfss-wheel-fresh-stock-b/runtime.sha256'
    attest(proof, '96278732715bef162b65b47914a5951d74d5aa5393d57f1b451be41b0efa9ba0')
    identities = {Path(name): digest for digest, name in (line.split(maxsplit=1) for line in
                  proof.read_text().splitlines())}
    require(len(identities) == 8 and all(path.parent == RUNTIME for path in identities), 'inventaire stage inattendu')
    for path, digest in identities.items():
        attest(path, digest)
    attest(CUDART, 'be114eaabb3f3251cf30b6e334be5e8c3cf1b12c0a11c17295a810dd83cc141a')
    return identities


def ifnet_builder_args(ifnet, plan, layers):
    # TRT 11.5 : le type est celui de l'ONNX fortement typé ; ces options ne prennent que le layout.
    return [RUNTIME / 'trtexec', f'--onnx={ifnet}', '--device=0', '--stronglyTyped', '--skipInference',
            '--builderOptimizationLevel=3', '--tilingOptimizationLevel=0', '--noCompilationCache',
            '--profilingVerbosity=detailed', '--inputIOFormats=chw,chw,chw', '--outputIOFormats=chw',
            f'--saveEngine={plan}', f'--exportLayerInfo={layers}']


def experiment(out, host, work, fixtures, identities, diagnostic=False, expanded=False):
    for label, fixture in fixtures:
        # L’oracle absolu doit d’abord accepter le témoin, y compris pour la nouvelle scène.
        compare(out, f'{label}-reference113', fixture, fixture[2])
    ifnet, plan = work / 'ifnet.onnx', work / 'ifnet.engine'
    run(out, 'extract', [host / 'extract-ifnet', 'extract', MODEL, ifnet])
    attest(ifnet, IFNET_SHA, IFNET_BYTES)
    require(not plan.exists(), 'plan initial déjà présent')
    layers = out / 'ifnet-builder.layers.json'
    plan_mib = 192 if expanded else 64
    run(out, 'cold', ifnet_builder_args(ifnet, plan, layers), seconds=240, exact_runtime=True, max_mib=plan_mib)
    require(0 < plan.stat().st_size <= plan_mib * MIB, 'plan hors budget')
    dump(out / 'identity.json', {'fusion_sha256': MODEL_SHA, 'ifnet_sha256': sha(ifnet), 'plan_sha256': sha(plan),
                                'plan_bytes': plan.stat().st_size, 'probe_sha256': sha(host / 'run-split'),
                                'runtime': {str(path): digest for path, digest in identities.items()}})
    for label, fixture in fixtures:
        result, inspected = work / f'{label}.f16', out / f'{label}.layers.json'
        run(out, f'{label}-infer', [host / 'run-split', 'infer', MODEL, plan, fixture[0], result, inspected],
            seconds=90, exact_runtime=True)
        compare(out, f'{label}-compare', fixture, result)
        dump(out / f'{label}-inspector.json', inspect_files(layers, inspected))
    dump(out / 'decision.json', {'numerical_pass': [label for label, _ in fixtures],
                                'graphics_diagnostic': diagnostic, 'expanded_plan_diagnostic': expanded,
                                'scope': 'parité isolée uniquement, sans verdict de disponibilité ou cadence'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', type=Path)
    p.add_argument('--second', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--local-authorized', action='store_true')
    p.add_argument('--exact-preflight', action='store_true', help='authentifier aussi la pile sur disque, sans la charger')
    p.add_argument('--graphics-diagnostic', action='store_true',
                   help='stress distinct sous activité graphique ; aucune qualification de temps ou de tactiques')
    p.add_argument('--expanded-plan-diagnostic', action='store_true',
                   help='diagnostic uniquement : taille IFNet bornée à 192 Mio, budget normal inchangé à 64 Mio')
    a = p.parse_args()
    require(not a.graphics_diagnostic or a.local_authorized and a.second and a.out is not None and
            a.out.name.startswith('graphics-diagnostic-'), 'diagnostic distinct : deux paires et nom de sortie requis')
    require(not a.expanded_plan_diagnostic or a.graphics_diagnostic and a.host is not None and
            a.host.name.endswith('-expanded-20261130'), 'budget élargi : hôte diagnostic distinct requis')
    attest(MODEL, MODEL_SHA, 26504467)
    attest(COMPARE, COMPARE_SHA)
    fixtures = [('historical', baseline_fixture())]
    if a.second:
        fixtures.append(('second', second_fixture(a.second.resolve())))
    for label, fixture in fixtures:
        validate_fixture(*fixture)
        print(f'{label} : modèle, neuf entrées, oracle et témoin authentifiés')
    identities = runtime_identity() if a.exact_preflight or a.local_authorized else {}
    if identities:
        print(f'{len(identities)} fichiers roue/constructeur et libcudart authentifiés')
    if not a.local_authorized:
        return
    require(a.host and a.out and a.out.resolve().parent == HERE and not a.out.exists(), 'sortie neuve sous le kit requise')
    require(shutil.disk_usage('/dev/shm').free > (1024 if a.expanded_plan_diagnostic else 512) * MIB,
            'espace privé RAM insuffisant')
    with gpu_lock(quiet=not a.graphics_diagnostic), tempfile.TemporaryDirectory(dir='/dev/shm', prefix='kirari-ifnet-gridnet-') as temp:
        counters = require_graphics_diagnostic() if a.graphics_diagnostic else None
        a.out.mkdir()
        if counters is not None:
            dump(a.out / 'graphics-diagnostic.json', {**counters, 'scope': 'diagnostic uniquement, non qualifié au repos'})
        experiment(a.out.resolve(), a.host.resolve(), Path(temp), fixtures, identities, a.graphics_diagnostic,
                   a.expanded_plan_diagnostic)


if __name__ == '__main__':
    main()
