"""Pilote TFix partitions : oracles CPU puis GPU explicitement sous les deux verrous, sans produit modifié."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import time
import tomllib

import numpy as np

import partition_supports as derive

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'tools/bench/span_native'))
from qualify_trt_linear import bindings, candidate_eligible, inputs, layout, metrics  # noqa: E402

PARTS = HERE / 'partitions-half-derive'
CAMPAIGN = ROOT / 'build/chantier-nvidia'
UPGRADE = CAMPAIGN / 'upgrade-11.5-20261130'
STAGE = UPGRADE / 'cert-exact-stage/stage'
TRT = STAGE / 'trtexec'
BENCH = HERE / 'partition-bench'
GPU_UUID = 'GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31'
BENCH_SHA = '2cf42fda1a89ca0e0ac02cf824fce82a33b7143c542f2f1c33246858e81aa310'
BENCH_SOURCE_SHA = '620e9b1875f582a89ffb9e9e30199b9ddcc69c5487a9fef0e088e816da4276ce'
LOCK_SHA = 'ba55be0fefb0ed27eb4268f5b75a80e0bd4c7401edd481f6db115d276c2dd95e'
PINNED_FIRST = Path('/tmp/kirari-tfix-s1-b2-conf-first2-20261129/manifest.json')
SECOND = {
    'bloc2': Path('/tmp/kirari-tfix-b2-hwc8.cqlP76/cpu-real/first013/manifest.json'),
    'conf': Path('/tmp/kirari-tfix-s1-conf-first13-20261129/manifest.json'),
}
CAPTURE_SHA = {
    PINNED_FIRST: 'b38d47630561ab2b2ecbdd0e761f9b4a46d2cd99e5b812aaf8f494baf1e41696',
    SECOND['bloc2']: '1131d4828c105213b9d7c1050c5d42430d1e6c2482ce2385c7aca5f760334018',
    SECOND['conf']: 'b73f11d3c5b6d783fa44a91f1d52c342d0566a17be75319315cbd09696670850',
}
OLD_B2 = CAMPAIGN / 'lot3-tfix-bloc2-tuner-20261128'
OLD_CONF = CAMPAIGN / 'tfix-conf-layout-20261129'
MIN_PSNR = 45.0
EXPECTED_ORACLE = {
    'bloc2': {'synth-0': '89f3f72efbcd3ef3e65c0618480354a14e5295cb9f7f1a97c2912bc73bbc78f3',
              'synth-1': '1b3a33793350700f3651487bb408e775fea0c6693cbf5731b73821a66aa9b26a',
              'real-002': '54359005fdb7412ea714433f065d199c70be5870e681392cf174be49be5ac1de',
              'real-013': '474e5586665c3614ac9f6fd5f03ff8b8da1bc2dc87c7347bc437c6c60ea3f1d6'},
    'conf': {'synth-0': '6686710089c90ee9668c7fcf09b5fc71fcdd9789e6a7e236f152e625dab32e8f',
             'real-002': '922e921481e672afb1fedd8bcaf573b7dee742f8ffac7813f621263786e65e8b',
             'real-013': '2eb777e25347555dd4e9e773ddbd6e0c8bd9731366ba076b45c1e5cedc01f136'},
}
ROLES = {
    'bloc2': {'input': (6, 26, 270, 480), 'output': (6, 11, 68, 120),
              'names': ('/aligner/blocks.2/Concat_output_0', '/aligner/blocks.2/out_conv/Conv_output_0'),
              'groups': ((0, 2), (2, 3), (3, 11)), 'role_names': ('flow_xy', 'mask', 'attributes')},
    'conf': {'input': (6, 25, 270, 480), 'output': (6, 1, 270, 480),
             'names': ('/conf_head/Concat_output_0', '/conf_head/net/net.2/Conv_output_0'),
             'groups': (), 'role_names': ()},
}


def require(test, error):
    if not test:
        raise RuntimeError(error)


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def read_json(path):
    return json.loads(Path(path).read_text())


def bytes_of(shape, itemsize=2):
    return int(np.prod(shape, dtype=np.int64)) * itemsize


def read_raw(path, shape, dtype, expected=None):
    path = Path(path)
    require(path.stat().st_size == bytes_of(shape, np.dtype(dtype).itemsize), f'taille différente : {path}')
    if expected is not None:
        require(sha(path) == expected, f'empreinte différente : {path}')
    return np.fromfile(path, dtype=dtype).reshape(shape)


def quality(role, actual, oracle):
    groups = ROLES[role]['groups']
    require(actual.shape == oracle.shape and actual.ndim == 4 and actual.shape[0] == 6, 'forme qualité')
    return {'whole': metrics(actual, oracle, groups),
            'supports': [metrics(actual[k:k+1], oracle[k:k+1], groups) for k in range(6)]}


def gate(role, trial, baseline=None):
    rows = [trial['whole'], *trial['supports']]
    if not all(not row['nonfinite'] and row['min_psnr_db'] >= MIN_PSNR for row in rows):
        return False
    if baseline is None:
        return True
    return gate(role, baseline) and all(candidate_eligible(a, b, MIN_PSNR, ROLES[role]['groups'])
                                       for a, b in zip(rows, [baseline['whole'], *baseline['supports']], strict=True))


def compare_words(actual, baseline):
    require(actual.shape == baseline.shape and actual.dtype == baseline.dtype, 'forme/precision différentes')
    size = actual.dtype.itemsize
    words = np.dtype(f'<u{size}')
    delta = np.abs(actual.astype(np.float64) - baseline.astype(np.float64))
    changed = int(np.count_nonzero(actual.view(words) != baseline.view(words)))
    return {'changed_words': changed, 'bit_identical': changed == 0, 'count': int(actual.size),
            'max_abs': float(np.max(delta)), 'p99_abs': float(np.quantile(delta, .99))}


def model_proof():
    proof = read_json(PARTS / 'proof.json')
    require(proof['source_manifest_sha256'] == CAPTURE_SHA[PINNED_FIRST], 'dérivation d’un autre corpus')
    require(set(proof['pieces']) == set(ROLES), 'rôles dérivés différents')
    result = {}
    for role, entry in proof['pieces'].items():
        model = Path(entry['source'])
        require(sha(model) == entry['source_sha256'], f'graphe original changé : {role}')
        paths = {'original': {'path': str(model), 'sha256': sha(model)}}
        for n in (6, 3, 2, 1):
            path = PARTS / f'{role}-batch{n}.onnx'
            wanted = (n, *ROLES[role]['output'][1:])
            meta = entry['batches'][str(n)]
            require(sha(path) == meta['sha256'] and tuple(meta['output_shape']) == wanted, f'dérivation {role} N{n}')
            paths[str(n)] = {'path': str(path), 'sha256': sha(path), 'output': list(wanted)}
        result[role] = paths
    return result


def checked_capture(role, manifest, first, model):
    info = read_json(manifest)
    require(sha(manifest) == CAPTURE_SHA[manifest], 'capture non épinglée')
    require(info['providers'] == ['CPUExecutionProvider'] and info['model_sha256'] == sha(info['model']) and
            info['video_sha256'] == sha(info['video']), 'origine vidéo/poids/capture CPU incohérente')
    name = ROLES[role]['names'][0]
    piece = info['pieces'][name]
    require(piece['piece'] == model['path'] and piece['piece_sha256'] == model['sha256'] and
            piece['role'] == role and tuple(piece['shape']) == ROLES[role]['input'], 'pièce de capture différente')
    window, = info['windows']
    require(window['first'] == first and len(window['pts']) == 7, 'fenêtre PTS différente')
    item, = (i for i in window['inputs'] if i['role'] == role)
    path = manifest.parent / item['input']
    require(tuple(item['shape']) == ROLES[role]['input'] and item['bytes'] == path.stat().st_size and
            sha(path) == item['input_sha256'], 'capture de l’entrée différente')
    return {'case': f'real-{first:03}', 'input': str(path), 'input_sha': sha(path),
            'capture': str(manifest), 'capture_sha': sha(manifest), 'pts': window['pts'],
            'window_half_sha': window['window_half_sha256']}


def fixtures(out, models):
    result = {}
    old_conf = read_json(OLD_CONF / 'qualification.json')['cases']
    for role in ROLES:
        real = [checked_capture(role, PINNED_FIRST, 2, models[role]['original']),
                checked_capture(role, SECOND[role], 13, models[role]['original'])]
        if role == 'bloc2':
            rows = []
            expected = ('213072be9889242fadf534ad7585bbe3f78db58b5601308a932af4ca82ca7aac',
                        '5d2a4e7ffd19063d0a51f942b73a14f24de5759683803d0b2581ef550f6223ba')
            for i, want in enumerate(expected):
                path = OLD_B2 / f'pair-{i}/input.f16'
                copied, = (OLD_B2 / f'pair-{i}/baseline').glob('*.input.*.raw')
                archived, = (OLD_B2 / f'pair-{i}/baseline').glob('*.output.*.raw')
                require(sha(path) == sha(copied) == want, 'mire historique B2 différente')
                rows.append({'case': f'synth-{i}', 'input': str(path), 'input_sha': want,
                             'archived_gpu': str(archived), 'archived_gpu_sha': sha(archived),
                             'archived_origin': 'TRT 11.3 B2 historique (qualité seulement)'})
        else:
            path = out / 'conf-mire-uniforme.input.f16'
            next(inputs(ROLES[role]['input'])).tofile(path)
            require(sha(path) == old_conf[0]['input_logical_sha256'], 'mire historique tête différente')
            rows = [{'case': 'synth-0', 'input': str(path), 'input_sha': sha(path)}]
        result[role] = [*rows, *real]
        if role == 'conf':
            for i, row in enumerate(result[role]):
                archived, = (OLD_CONF / f'case-{i}/chw-115').glob('*.output.*.raw')
                old = old_conf[i]
                require(row['input_sha'] == old['input_logical_sha256'] and
                        sha(archived) == old['plans']['chw-115']['output_raw_sha256'], 'sortie CHW historique différente')
                row.update(archived_gpu=str(archived), archived_gpu_sha=sha(archived),
                           archived_origin='TRT 11.5 CHW tar 5/3 (qualité seulement)')
    require(result['bloc2'][-1]['pts'] == result['conf'][-1]['pts'] and
            result['bloc2'][-1]['window_half_sha'] == result['conf'][-1]['window_half_sha'], 'capture 013 non appariée')
    return result


def cpu_session(path, optimized):
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    opt.enable_cpu_mem_arena = False
    opt.enable_mem_pattern = False
    opt.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimized else
                                    ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    session = ort.InferenceSession(derive.fp32.promoted_bytes(str(path)), opt, providers=['CPUExecutionProvider'])
    require(session.get_providers() == ['CPUExecutionProvider'], 'oracle CPU seulement')
    return session


def run_cpu(session, role, source, batch):
    spec = ROLES[role]
    ni, no = spec['names']
    require([(x.name, tuple(x.shape), x.type) for x in session.get_inputs()] ==
            [(ni, (batch, *spec['input'][1:]), 'tensor(float)')] and
            [(x.name, tuple(x.shape), x.type) for x in session.get_outputs()] ==
            [(no, (batch, *spec['output'][1:]), 'tensor(float)')], 'contrat ORT FP32 différent')
    output, = session.run([no], {ni: source})
    require(output.dtype == np.float32 and output.shape == (batch, *spec['output'][1:]) and
            np.isfinite(output).all(), 'oracle non fini ou forme différente')
    return output


def prepare_cpu(out):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    require(out.parent == CAMPAIGN and not out.exists(), 'dossier CPU neuf sous chantier-nvidia requis')
    require(shutil.disk_usage(out.parent).free >= (512 << 20), '512 Mio disque requis')
    models = model_proof()
    out.mkdir(mode=0o700)
    cases = fixtures(out, models)
    proof = {'schema': 1, 'derived_manifest': str(PARTS / 'proof.json'), 'derived_sha': sha(PARTS / 'proof.json'),
             'ort': ort.__version__, 'providers': ['CPUExecutionProvider'], 'minimum_psnr': MIN_PSNR,
             'models': models, 'cases': cases, 'cpu_gate': False}
    write(out / 'manifest.json', proof)
    start = time.monotonic()
    for role, rows in cases.items():
        spec, paths = ROLES[role], models[role]
        active = cpu_session(paths['original']['path'], True)  # référence historique des gardes vidéo
        plain = cpu_session(paths['original']['path'], False)  # équivalence mathématique séparée
        candidates = {n: cpu_session(paths[str(n)]['path'], False) for n in (6, 3, 2, 1)}
        for row in rows:
            logical = read_raw(row['input'], spec['input'], '<f2', row['input_sha']).astype(np.float32)
            require(np.isfinite(logical).all(), 'entrée non finie')
            reference = run_cpu(active, role, logical, 6)
            plain_reference = run_cpu(plain, role, logical, 6)
            oracle_path = out / f'{role}-{row["case"]}.oracle.f32'
            reference.astype('<f4', copy=False).tofile(oracle_path)
            require(sha(oracle_path) == EXPECTED_ORACLE[role][row['case']], 'oracle historique ORT FP32 changé')
            row.update(oracle=str(oracle_path), oracle_sha=sha(oracle_path),
                       cpu_optimized_vs_unoptimized=compare_words(reference, plain_reference), cpu_partitions={})
            row['cpu_gate'] = gate(role, quality(role, plain_reference, reference))
            for n, session in candidates.items():
                got = np.concatenate([run_cpu(session, role, logical[i:i+n], n) for i in range(0, 6, n)])
                equality = compare_words(got, plain_reference)
                q = quality(role, got, reference)
                eligible = gate(role, q)
                # Si ORT commute les sommations selon le lot, l'égalité bit à bit n'est pas une loi
                # mathématique. Le GPU sera toujours jugé sur le même oracle N6 FP32 original.
                row['cpu_partitions'][str(n)] = {'vs_unoptimized_original': equality, 'vs_optimized_quality': q,
                                                 'absolute_gate': eligible}
                row['cpu_gate'] &= eligible
            print(role, row['case'], 'CPU', row['cpu_gate'],
                  {k: x['vs_unoptimized_original']['changed_words'] for k, x in row['cpu_partitions'].items()}, flush=True)
            write(out / 'manifest.json', proof)
        del active, plain, candidates
    proof['cpu_gate'] = all(r['cpu_gate'] for rows in cases.values() for r in rows)
    proof['elapsed_seconds'] = time.monotonic() - start
    write(out / 'manifest.json', proof)
    require(proof['cpu_gate'], 'oracle CPU partition absolu rouge')
    print(f'Oracles CPU FP32 réels et mires prêts en {proof["elapsed_seconds"]:.1f}s')


def verified_cpu(cpu):
    proof = read_json(cpu / 'manifest.json')
    require(proof['schema'] == 1 and proof['cpu_gate'] and proof['providers'] == ['CPUExecutionProvider'] and
            proof['minimum_psnr'] == MIN_PSNR and proof['models'] == model_proof() and
            proof['derived_sha'] == sha(PARTS / 'proof.json'), 'preuve CPU différente ou rouge')
    require(set(proof['cases']) == set(EXPECTED_ORACLE), 'rôles CPU manquants')
    for role, rows in proof['cases'].items():
        require([r['case'] for r in rows] == list(EXPECTED_ORACLE[role]), 'mires/ordre CPU différents')
        for row in rows:
            require(row['cpu_gate'] and set(row['cpu_partitions']) == {'1', '2', '3', '6'}, 'partition CPU manquante')
            require(row['oracle_sha'] == EXPECTED_ORACLE[role][row['case']], 'oracle de garde historique différent')
            read_raw(row['input'], ROLES[role]['input'], '<f2', row['input_sha'])
            read_raw(row['oracle'], ROLES[role]['output'], '<f4', row['oracle_sha'])
            if 'archived_gpu' in row:
                read_raw(row['archived_gpu'], ROLES[role]['output'], '<f2', row['archived_gpu_sha'])
            if 'capture' in row:
                require(sha(row['capture']) == row['capture_sha'], 'capture modifiée')
    return proof


def alignment(role, n):
    result = {}
    for kind in ('input', 'output'):
        per = bytes_of(ROLES[role][kind][1:])
        size = n * per
        offsets = [i*size for i in range(6//n)]
        aligned = [offset % 256 == 0 for offset in offsets]
        padded = ((size+255)//256)*256
        result[kind] = {'group_bytes': size, 'offsets': offsets, 'all_direct_256_aligned': all(aligned),
                        'padding_between_groups_bytes': (padded-size)*(len(offsets)-1),
                        'misaligned_groups': sum(not x for x in aligned),
                        'copy_min_bytes_if_only_misaligned': sum(not x for x in aligned)*size,
                        'copy_conservative_traffic_read_write_bytes': 0 if all(aligned) else 2*6*per}
    return result


def runtime_env():
    env = os.environ.copy()
    for name in ('LD_PRELOAD', 'LD_AUDIT', 'LD_DEBUG', 'LD_DEBUG_OUTPUT'):
        env.pop(name, None)
    env['LD_LIBRARY_PATH'] = f'{STAGE}:/opt/cuda/lib64'
    env['CUDA_VISIBLE_DEVICES'] = GPU_UUID
    return env


def verify_runtime():
    lock = UPGRADE / 'src/tools/release/nvidia-vendor/tensorrt-linux-x64.lock'
    require(sha(lock) == LOCK_SHA, 'verrou fournisseur différent')
    pins = [x for x in tomllib.loads(lock.read_text())['vendor_file'] if x.get('arch', '') in ('', 'sm89')]
    require(len(pins) == 8, 'runtime Ada incomplet')
    result = {'lock': str(lock), 'lock_sha': sha(lock), 'stage': str(STAGE), 'files': {}}
    for pin in pins:
        path = STAGE / pin['name']
        require(path.stat().st_size == pin['size'] and sha(path) == pin['sha256'], f'librairie différente : {path}')
        result['files'][pin['name']] = pin['sha256']
    require(sha(BENCH) == BENCH_SHA and sha(HERE/'partition_bench.cpp') == BENCH_SOURCE_SHA, 'banc compilé différent')
    for binary in (TRT, BENCH):
        loader = subprocess.check_output(['ldd', str(binary)], env=runtime_env(), text=True)
        # Le trtexec NVIDIA brut dépend directement du parser mais ouvre libnvinfer par dlopen.
        # Le banc C++ en dépend directement ; le chargement dynamique CLI est attesté à chaque build/inspect.
        soname = 'libnvonnxparser.so.11' if binary == TRT else 'libnvinfer.so.11'
        require(f'{soname} => {STAGE}/{soname}' in loader and 'not found' not in loader,
                f'runtime effectif différent : {binary}')
        # ASLR change les adresses entre l'attestation initiale/finale, pas les chemins résolus.
        result[f'loader_{binary.name}'] = re.sub(r'\s+\(0x[0-9a-fA-F]+\)', '', loader)
    cudart = Path('/opt/cuda/lib64/libcudart.so.13')
    require(cudart.resolve().name == 'libcudart.so.13.5.37', 'CUDA exact 13.5.37 absent')
    result['cudart_sha'] = sha(cudart)
    jitlink = Path('/opt/cuda/lib64/libnvJitLink.so.13')
    require(jitlink.resolve().name == 'libnvJitLink.so.13.5.37', 'JIT Link exact 13.5.37 absent')
    result['nvjitlink_sha'] = sha(jitlink)
    return result


def assert_lock():
    for fd, lock in ((9, Path('/run/user/1000/kirari-banc-zml-1000.lock')), (8, CAMPAIGN/'rtx.lock')):
        want, actual = lock.stat(), os.fstat(fd)
        require((want.st_dev, want.st_ino) == (actual.st_dev, actual.st_ino), 'descripteur de verrou incorrect')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def guard(out):
    require(shutil.disk_usage(out).free >= (1024 << 20), '1 Gio libre minimum pendant le banc')
    for process in ('kirari', 'trtexec', 'nvcc'):
        require(subprocess.run(['pgrep', '-x', process], capture_output=True).returncode == 1,
                f'autre banc/lecture présent : {process}')


def limit_file():
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 << 20, 256 << 20))


def invoke(args, directory, name, out, timeout=900):
    guard(out)
    command = list(map(str, args))
    write(directory / f'{name}.command.json', command)
    env = runtime_env()
    if command[0] == str(TRT):
        env['LD_DEBUG'] = 'libs'
        env['LD_DEBUG_OUTPUT'] = str(directory / f'{name}.loader')
    with (directory / f'{name}.log').open('w') as log:
        subprocess.run(command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
                       timeout=timeout, check=True, preexec_fn=limit_file)
    if command[0] == str(TRT):
        traces = sorted(directory.glob(f'{name}.loader.*'))
        require(traces, 'trace loader raw trtexec absente')
        trace = '\n'.join(p.read_text(errors='replace') for p in traces)
        require(all(f'calling init: {STAGE}/{soname}' in trace for soname in ('libnvinfer.so.11', 'libnvonnxparser.so.11')),
                'dlopen du constructeur hors runtime exact')
    return directory / f'{name}.log'


def check_inspector(path, role, n):
    spec = ROLES[role]
    pair = bindings(path)
    for tensor, name, shape in zip(pair, spec['names'], (spec['input'], spec['output']), strict=True):
        wanted = (n, *shape[1:])
        require(tensor['Name'] == name and tuple(tensor['Dimensions']) == wanted and layout(tensor) == 'chw' and
                tensor['Location'] == 'Device' and tensor['IsShapeInferenceIO'] is False and
                len(tensor['ProfileInfo']) == 1, f'binding LINEAR FP16 mauvais {role} N{n}: {tensor}')
    profile = pair[0]['ProfileInfo'][0]
    require(all(tuple(profile[k]) == (n, *spec['input'][1:]) for k in ('MinShape', 'OptShape', 'MaxShape')),
            'profil statique différent')
    layers = read_json(path)['Layers']
    return {'inspector_sha': sha(path), 'layers': len(layers),
            'reformats': sum('Reformat' in str(x.get('LayerType', '')) for x in layers),
            'tactics': [x.get('TacticValue') for x in layers], 'bindings': list(pair)}


def build_plan(out, role, n, model):
    d = out / 'plans' / role / f'N{n}'
    d.mkdir(parents=True)
    plan = d / 'final.plan'
    require(sha(model['path']) == model['sha256'], 'graphe modifié')
    # N6 est le graphe original non modifié ; même recette CHW 5/3 pour chacun des lots.
    args = [TRT, f'--onnx={model["path"]}', '--device=0', '--builderOptimizationLevel=5',
            '--tilingOptimizationLevel=3', '--inputIOFormats=chw', '--outputIOFormats=chw',
            '--profilingVerbosity=detailed', f'--saveEngine={plan}', f'--timingCacheFile={d/"timing.cache"}',
            f'--exportLayerInfo={d/"build.layers.json"}', '--skipInference']
    log = invoke(args, d, 'build', out)
    require('TensorRT v110500' in log.read_text(), 'constructeur TensorRT différent')
    require(0 < plan.stat().st_size <= (256 << 20), 'taille plan inattendue')
    a = check_inspector(d/'build.layers.json', role, n)
    invoke([TRT, f'--loadEngine={plan}', '--device=0', '--skipInference',
            f'--exportLayerInfo={d/"loaded.layers.json"}'], d, 'inspect', out)
    b = check_inspector(d/'loaded.layers.json', role, n)
    info = {'plan': str(plan), 'sha': sha(plan), 'bytes': plan.stat().st_size, 'model': model,
            'build_inspector': a, 'loaded_inspector': b, 'alignment': alignment(role, n)}
    write(d/'plan.json', info)
    return info


def mem_report(log):
    expected = ['before', 'baseline', 'partition', 'captured']
    rows = [line.split(',') for line in log.read_text().splitlines() if line.startswith('memory,')]
    require([x[1] for x in rows] == expected and all(len(x) == 4 for x in rows), 'mesures VRAM incomplètes')
    available = {row[1]: int(row[2]) for row in rows}
    total = {int(row[3]) for row in rows}
    require(len(total) == 1 and all(0 < v <= next(iter(total)) for v in available.values()), 'VRAM incohérente')
    return {'available_bytes': available, 'total_bytes': next(iter(total)),
            'baseline_increment_bytes': available['before']-available['baseline'],
            'partition_second_increment_bytes': available['baseline']-available['partition'],
            'both_graphs_increment_bytes': available['partition']-available['captured']}


def summarize_timing(log, lane):
    data = [x.split(',') for x in log.read_text().splitlines() if x.startswith('sample,')]
    require(len(data) == 240, 'ABBA incomplet (2 x 4 x 30)')
    rows = []
    for cycle in range(2):
        for window in range(4):
            expected = lane if ((window in (1, 2)) != (cycle == 1)) else 'baseline'
            chunk = data[(cycle*4+window)*30:(cycle*4+window+1)*30]
            require(all(len(x) == 6 and x[1] == expected and int(x[2]) == cycle and int(x[3]) == window and
                        int(x[4]) == i for i, x in enumerate(chunk)), 'ordre ABBA/capture différent')
            values = np.asarray([float(x[5]) for x in chunk])
            require(np.isfinite(values).all() and (values > 0).all(), 'chrono invalide')
            q = np.quantile(values, (.5, .95, .99))
            rows.append({'cycle': cycle, 'window': window, 'kind': expected,
                         **dict(zip(('p50', 'p95', 'p99'), map(float, q), strict=True))})
    rounds = []
    for cycle in range(2):
        r = [x for x in rows if x['cycle'] == cycle]
        summary = lambda kind: {k: float(np.median([x[k] for x in r if x['kind'] == kind]))
                                for k in ('p50', 'p95', 'p99')}
        a, b = summary('baseline'), summary(lane)
        gains = {k: 100*(1-b[k]/a[k]) for k in ('p50', 'p95')}
        pooled = {kind: float(np.quantile([float(x[5]) for x in data if x[1] == kind and int(x[2]) == cycle], .99))
                  for kind in ('baseline', lane)}
        rounds.append({'baseline': a, 'partition': b, 'gains_pct': gains,
                       'pooled_p99': pooled, 'eligible': all(v >= 5 for v in gains.values()) and
                       b['p99'] <= a['p99'] and pooled[lane] <= pooled['baseline']})
    return {'windows': rows, 'rounds': rounds, 'eligible': all(r['eligible'] for r in rounds)}


def parity_case(out, role, n, plans, row):
    report = {'case': row['case'], 'input_sha': row['input_sha'], 'oracle_sha': row['oracle_sha'], 'modes': {}}
    spec = ROLES[role]
    read_raw(row['input'], spec['input'], '<f2', row['input_sha'])
    oracle = read_raw(row['oracle'], spec['output'], '<f4', row['oracle_sha'])
    old = None
    if 'archived_gpu' in row:
        old = quality(role, read_raw(row['archived_gpu'], spec['output'], '<f2', row['archived_gpu_sha']), oracle)
        report['archived_baseline_quality'] = old
    paths = {}
    for lane in ('serial', 'parallel'):
        d = out / 'parity' / role / f'N{n}' / row['case'] / lane
        d.mkdir(parents=True)
        for p in plans.values():
            require(sha(p['plan']) == p['sha'], 'plan modifié après Inspector')
        log = invoke([BENCH, 'parity', lane, plans[6]['plan'], plans[n]['plan'], n, row['input'], d], d, 'parity', out)
        base, trial = (read_raw(d / f'{label}.f16', spec['output'], '<f2') for label in ('baseline', 'partition'))
        qa, qb = quality(role, base, oracle), quality(role, trial, oracle)
        base_ok = gate(role, qa, old)
        report['modes'][lane] = {'directory': str(d), 'baseline_sha': sha(d/'baseline.f16'),
                                 'partition_sha': sha(d/'partition.f16'), 'baseline_quality': qa,
                                 'partition_quality': qb, 'candidate_vs_baseline_words': compare_words(trial, base)
                                 if np.isfinite(base).all() and np.isfinite(trial).all() else None,
                                 'memory': mem_report(log), 'baseline_eligible': base_ok,
                                 'eligible': base_ok and gate(role, qb, qa)}
        paths[lane] = (base, trial)
    eq = {label: bool(np.array_equal(paths['serial'][i].view('<u2'), paths['parallel'][i].view('<u2')))
          for i, label in enumerate(('baseline', 'partition'))}
    report['series_parallel_bit_exact'] = eq
    report['eligible'] = all(eq.values()) and all(r['eligible'] for r in report['modes'].values())
    write(out/'parity'/role/f'N{n}'/row['case']/'quality.json', report)
    print(role, n, row['case'], 'GPU parity', report['eligible'], flush=True)
    return report


def parse_batches(text):
    batches = tuple(map(int, text.split(',')))
    if not batches or len(set(batches)) != len(batches) or any(n not in (3, 2, 1) for n in batches):
        raise ValueError('N=3,2,1 sans répétition')
    return batches


def timing_allowed(parity):
    return bool(parity) and all(row['eligible'] for row in parity)


def timing_inputs_complete(proof, batches, parity):
    expected = {(role, n, item['case']) for role in ROLES for n in batches for item in proof['cases'][role]}
    actual = [(r['role'], r['batch'], r['case']) for r in parity]
    return timing_allowed(parity) and len(actual) == len(expected) and set(actual) == expected


def telemetry():
    result = subprocess.check_output(['nvidia-smi', '--id=' + GPU_UUID,
                                      '--query-gpu=uuid,name,driver_version,temperature.gpu,power.draw,clocks.sm,memory.used',
                                      '--format=csv'], text=True)
    require(GPU_UUID in result and 'NVIDIA GeForce RTX 4070 Ti' in result, 'GPU matériel différent')
    return result


def timing_stage(proof, out, batches, result, decision):
    require(timing_inputs_complete(proof, batches, result['parity']), 'parité pertinente incomplète ou rouge')
    # Les deux modes/captures restent des processus indépendants, et le banc revérifie les octets
    # de la parité avant les mesures. La dernière capture réelle (013) est le même cas des deux rôles.
    for role in ROLES:
        real = proof['cases'][role][-1]
        require(real['case'] == 'real-013', 'mire chrono différente')
        for n in batches:
            plans = result['plans'][role]
            parity, = (row for row in result['parity'] if row['role'] == role and row['batch'] == n and
                        row['case'] == real['case'])
            for lane in ('serial', 'parallel'):
                d = out/'parity'/role/f'N{n}'/real['case']/lane
                require(sha(real['input']) == real['input_sha'] and sha(plans[6]['plan']) == plans[6]['sha'] and
                        sha(plans[n]['plan']) == plans[n]['sha'], 'entrée ou plan modifié avant chrono')
                require(all(sha(d/f'{label}.f16') == parity['modes'][lane][f'{label}_sha']
                            for label in ('baseline', 'partition')), 'sortie qualifiée modifiée avant chrono')
                log = invoke([BENCH, 'bench', lane, plans[6]['plan'], plans[n]['plan'], n, real['input'], d],
                             d, 'timing', out, timeout=300)
                record = {'role': role, 'batch': n, 'lane': lane, 'alignment': alignment(role, n),
                          'memory': mem_report(log), **summarize_timing(log, lane)}
                result['timing'].append(record)
                write(decision, result)
    result['scope'] = 'captured isolated B2 or head only; align/copy, glue and complete window unmeasured'
    result['local_timing_winners'] = [{'role': r['role'], 'batch': r['batch'], 'lane': r['lane']}
                                      for r in result['timing'] if r['eligible']]


def gpu_run(cpu, out, batches, quality_only=False):
    assert_lock()
    require(out.parent == CAMPAIGN and not out.exists(), 'dossier GPU neuf requis')
    guard(out.parent)
    proof, runtime = verified_cpu(cpu), verify_runtime()
    out.mkdir(mode=0o700)
    write(out/'runtime.json', runtime)
    result = {'cpu_manifest': str(cpu/'manifest.json'), 'cpu_manifest_sha': sha(cpu/'manifest.json'),
              'batches': batches, 'plans': {}, 'parity': [], 'timing': [], 'quality_green': False,
              'quality_only': quality_only}
    try:
        (out/'gpu-before.csv').write_text(telemetry())
        for role in ROLES:
            result['plans'][role] = {n: build_plan(out, role, n, proof['models'][role]['original' if n == 6 else str(n)])
                                     for n in (6, *batches)}
        write(out/'decision.json', result)
        for role in ROLES:
            for n in batches:
                for row in proof['cases'][role]:
                    result['parity'].append({'role': role, 'batch': n,
                                             **parity_case(out, role, n, result['plans'][role], row)})
                    write(out/'decision.json', result)
        result['quality_green'] = timing_inputs_complete(proof, batches, result['parity'])
        require(result['quality_green'], 'garde qualité rouge : aucun chrono')
        if quality_only:
            result['scope'] = 'FP32/FP16 GPU parity only; no timing pass requested'
            return
        timing_stage(proof, out, batches, result, out/'decision.json')
    except Exception as error:
        result['error'] = repr(error)
        raise
    finally:
        write(out/'decision.json', result)
        (out/'gpu-after.csv').write_text(telemetry())
        require(verify_runtime() == runtime, 'runtime différent après banc')


def resume_timing(cpu, out):
    assert_lock()
    original, decision = out/'decision.json', out/'timing-decision.json'
    require(out.parent == CAMPAIGN and original.is_file() and not decision.exists(), 'dossier de parité seul requis')
    guard(out)
    proof, runtime = verified_cpu(cpu), verify_runtime()
    result = json.loads(original.read_text())
    require(runtime == json.loads((out/'runtime.json').read_text()), 'runtime différent de celui de parité')
    require(result.get('quality_only') and result.get('quality_green') and not result.get('error') and
            not result.get('timing') and result.get('cpu_manifest') == str(cpu/'manifest.json') and
            result.get('cpu_manifest_sha') == sha(cpu/'manifest.json'), 'garde précédente absente ou modifiée')
    batches = parse_batches(','.join(map(str, result['batches'])))
    require(timing_inputs_complete(proof, batches, result['parity']), 'matrice de parité incomplète')
    for role in ROLES:
        result['plans'][role] = {int(n): plan for n, plan in result['plans'][role].items()}
        for plan in result['plans'][role].values():
            target = Path(plan['plan']).resolve(strict=True)
            require(target.is_relative_to(out/'plans') and sha(target) == plan['sha'], 'plan de parité différent')
    result.update(quality_only=False, resumed_from=str(original), resumed_from_sha=sha(original))
    try:
        (out/'gpu-before-timing.csv').write_text(telemetry())
        timing_stage(proof, out, batches, result, decision)
    except Exception as error:
        result['error'] = repr(error)
        raise
    finally:
        write(decision, result)
        (out/'gpu-after-timing.csv').write_text(telemetry())
        require(verify_runtime() == runtime, 'runtime différent après chrono')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    cpu = sub.add_parser('prepare-cpu')
    cpu.add_argument('out', type=Path)
    verify = sub.add_parser('verify-cpu')
    verify.add_argument('cpu', type=Path)
    gpu = sub.add_parser('run-gpu')
    gpu.add_argument('cpu', type=Path)
    gpu.add_argument('out', type=Path)
    gpu.add_argument('--batches', type=parse_batches, default=(3,))
    gpu.add_argument('--quality-only', action='store_true')
    timing = sub.add_parser('time-verified')
    timing.add_argument('cpu', type=Path)
    timing.add_argument('out', type=Path)
    args = p.parse_args()
    if args.mode == 'prepare-cpu':
        prepare_cpu(args.out.resolve())
    elif args.mode == 'verify-cpu':
        verified_cpu(args.cpu.resolve()); print('Preuve CPU complète, aucune commande GPU')
    elif args.mode == 'time-verified':
        resume_timing(args.cpu.resolve(), args.out.resolve())
    else:
        gpu_run(args.cpu.resolve(), args.out.resolve(), args.batches, args.quality_only)


if __name__ == '__main__':
    main()
