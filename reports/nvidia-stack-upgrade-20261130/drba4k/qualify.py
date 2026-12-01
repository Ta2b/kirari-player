"""Experiment only: raw TRT 11.5 compact DRBA 4K, no product/cache mutation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile

ROOT = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
OLD = ROOT / 'reports/drba4k-plan-20261129/reader-cold'
REAL = Path('/tmp/kirari-drba4k-prewarm-20261129/real-oracle')
REAL_METRICS = ROOT / 'build/chantier-nvidia/drba4k-raw-seed-20261129/metrics.json'
MODEL_SHA = '33943bec3fbaf2624673a7311e2ec52a300f2d5dd6e24c2a8ca0e0cee9764648'
REAL_OUTPUT_SHA = 'a1fe50f79864cb2d797d2c240b790d4586bd41f27493e7c7723461ef84f48601'
SHAPE = (1, 7, 2176, 3840)
OUT_SHAPE = (1, 3, 2176, 3840)
GROUPS = ((0, 1), (1, 2), (2, 3))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(value, detail):
    if not value:
        raise RuntimeError(detail)


def verify(path, expected):
    require(path.is_file() and sha(path) == expected, f'identité non conforme : {path}')


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def file_limit():
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    bound = 64 * 1024 * 1024
    if soft != resource.RLIM_INFINITY:
        bound = min(bound, soft)
    if hard != resource.RLIM_INFINITY:
        bound = min(bound, hard)
    resource.setrlimit(resource.RLIMIT_FSIZE, (bound, hard))


def run(args, command, cwd, label, limited=False, timeout=1200):
    write_json(cwd / f'{label}.command.json', command)
    env = dict(os.environ, LD_LIBRARY_PATH=str(args.runtime_dir))
    destination = cwd / f'{label}.log'
    with destination.open('w') as out:
        subprocess.run(command, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT,
                       check=True, timeout=timeout, preexec_fn=file_limit if limited else None)
    return destination


def trtexec_pass(args, command, cwd, label, limited=False):
    log = run(args, command, cwd, label, limited)
    contents = log.read_text(errors='replace')
    require(re.search(r'TensorRT v110500\].*\[b63\]', contents), 'version trtexec non attestée')
    require('&&&& PASSED' in contents, f'échec trtexec : {log}')


def build(args):
    args.work.mkdir(parents=True)  # dossier neuf : pas de plan/cache historique
    plan = args.work / 'candidate.engine'
    cache = args.work / 'timing.cache'
    pre = args.work / 'prewarm.layers.json'
    final = args.work / 'serialize.layers.json'
    # Même 3/0, mêmes entrées statiques, même ordre d'options que la recette compacte actuelle.
    common = [f'--onnx={args.model}', f'--device={args.device}', '--stronglyTyped', '--skipInference',
              '--builderOptimizationLevel=3', '--tilingOptimizationLevel=0', '--profilingVerbosity=detailed',
              f'--timingCacheFile={cache}']
    trtexec_pass(args, [str(args.trtexec), *common, f'--exportLayerInfo={pre}'], args.work,
                 'prewarm', limited=True)
    require(cache.is_file() and cache.stat().st_size > 0, 'préchauffage sans timing cache')
    require(not plan.exists(), 'préchauffage a sérialisé un plan froid')
    trtexec_pass(args, [str(args.trtexec), *common, f'--saveEngine={plan}', f'--exportLayerInfo={final}'],
                 args.work, 'serialize', limited=True)
    require(plan.is_file() and 0 < plan.stat().st_size <= 24_000_000, 'plan compact hors borne 24 Mo')
    first, second = read_json(pre), read_json(final)
    require(first == second and first.get('Layers'), 'Inspector builder absent ou changé après préwarm')
    inspector = run(args, [str(args.inspector), str(plan)], args.work, 'runtime-inspector')
    report = read_json(inspector)
    require(report.get('Layers'), 'rapport contextualisé absent')
    write_json(args.work / 'build-proof.json', {'plan_sha256': sha(plan), 'plan_bytes': plan.stat().st_size,
                                        'model_sha256': MODEL_SHA, 'trtexec_sha256': args.builder_sha,
                                        'builder_report_sha256': sha(final), 'runtime_report_sha256': sha(inspector),
                                        'runtime_dir': str(args.runtime_dir), 'timing_sha256': sha(cache),
                                        'layers': len(report['Layers']), 'candidate': 'not yet qualified'})


def infer(args, inputs, directory):
    plan = args.work / 'candidate.engine'
    directory.mkdir()
    cmd = [str(args.trtexec), f'--loadEngine={plan}', f'--device={args.device}',
           '--loadInputs=' + ','.join(f'{name}:{path}' for name, path in inputs.items()),
           '--warmUp=0', '--duration=0', '--iterations=1', '--dumpRawBindingsToFile']
    trtexec_pass(args, cmd, directory, 'infer')
    dumped = {p.name.split('.input.', 1)[0]: p for p in directory.glob('*.input.*.raw')}
    require(set(dumped) == set(inputs), 'noms des entrées inattendus')
    for name, path in dumped.items():
        require(path.stat().st_size == 7 * 2176 * 3840 * 2 and sha(path) == sha(inputs[name]),
                f'entrée modifiée ou format incompatible : {name}')
        path.unlink()  # copie générée et authentifiée de l'entrée, jamais le témoin
    outs = list(directory.glob('*.output.*.raw'))
    require(len(outs) == 1 and outs[0].name.startswith('out.output.') and
            outs[0].stat().st_size == 3 * 2176 * 3840 * 2, 'sortie FP16 linéaire inattendue')
    return outs[0]


def qualify(args):
    import numpy as np
    import onnxruntime as ort
    sys.path.insert(0, str(ROOT / 'tools/bench/qualite'))
    import fp32
    sys.path.insert(0, str(ROOT / 'tools/bench/span_native'))
    from qualify_trt_linear import metrics, candidate_eligible

    proof = read_json(args.work / 'build-proof.json')
    verify(args.work / 'candidate.engine', proof['plan_sha256'])
    verify(args.work / 'runtime-inspector.log', proof['runtime_report_sha256'])
    require(proof['trtexec_sha256'] == args.builder_sha, 'constructeur modifié depuis build')
    manifest = read_json(REAL / 'manifest.json')
    require(manifest['model_sha256'] == MODEL_SHA, 'oracle réel autre modèle')
    real_inputs = {key: REAL / f'{key}.f16' for key in ('pair01', 'pair12')}
    for key, path in real_inputs.items():
        verify(path, manifest['inputs'][key])
    verify(REAL / 'oracle.f32', manifest['oracle_sha256'])
    baseline = read_json(REAL_METRICS)
    require(baseline['output_sha256'] == REAL_OUTPUT_SHA, 'témoin réel inattendu')

    def score(output, oracle, base, name):
        got = metrics(np.fromfile(output, dtype='<f2').reshape(OUT_SHAPE), oracle, GROUPS)
        valid = candidate_eligible(got, base, 50., GROUPS)
        result = {'name': name, 'output_sha256': sha(output), 'baseline': base, 'candidate': got,
                  'eligible': valid, 'plan_sha256': proof['plan_sha256']}
        write_json(output.parent / 'metrics.json', result)
        require(valid, f'garde indépendante refusée : {output.parent / "metrics.json"}')
        return result

    result = [score(infer(args, real_inputs, args.work / 'real'),
                    np.fromfile(REAL / 'oracle.f32', dtype='<f4').reshape(OUT_SHAPE), baseline, 'real')]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(fp32.promoted_bytes(str(args.model)), opts, providers=['CPUExecutionProvider'])
    for pattern in range(2):
        label = f'synth-{pattern}'
        reference = read_json(OLD / label / 'metrics.json')
        require(ort.__version__ == reference['ort'], 'version ORT différente du témoin synthétique')
        # Deux fichiers de 117 Mo, générés une seule fois dans un répertoire privé et retirés au retour.
        with tempfile.TemporaryDirectory(dir=args.work) as scratch:
            inputs = {key: Path(scratch) / f'{key}.f16' for key in ('pair01', 'pair12')}
            for key, path in inputs.items():
                with path.open('wb') as out:
                    subprocess.run([str(args.mire), key, str(pattern)], stdout=out, check=True)
                verify(path, reference['inputs'][key])
            output = infer(args, inputs, args.work / label)
            feed = {key: np.fromfile(path, dtype='<f2').reshape(SHAPE).astype(np.float32)
                    for key, path in inputs.items()}
            oracle, = session.run(None, feed)
            del feed
            require(oracle.shape == OUT_SHAPE and oracle.dtype == np.float32 and np.isfinite(oracle).all(),
                    'oracle CPU non valide')
            require(hashlib.sha256(oracle.tobytes()).hexdigest() == reference['oracle_sha256'],
                    'oracle synthétique différent du témoin historique')
            result.append(score(output, oracle, reference['baseline'], label))
    write_json(args.work / 'numerical-proof.json', {'plan_sha256': proof['plan_sha256'], 'all_eligible': True,
               'cases': result, 'remaining': 'répétabilité, perf ABBA et intégration produit à qualifier'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['build', 'qualify'])
    # Le runtime exact peut lier le constructeur officiel authentifié. Conserver le chemin
    # lexical adjacent pour vérifier l'origine de chargement, puis vérifier les octets via verify.
    p.add_argument('--trtexec', required=True, type=lambda x: Path(x).absolute())
    for name in ('runtime-dir', 'model', 'work', 'inspector', 'mire'):
        p.add_argument('--' + name, required=True, type=lambda x: Path(x).resolve())
    p.add_argument('--builder-sha', required=True)
    p.add_argument('--device', type=int, default=0)
    args = p.parse_args()
    require(args.device == 0, 'inspecteur utilise le GPU CUDA ordinal 0 (ne pas changer le mapping)')
    verify(args.trtexec, args.builder_sha)
    verify(args.model, MODEL_SHA)
    require(args.runtime_dir.is_dir() and args.trtexec.parent == args.runtime_dir, 'runtime privé incohérent')
    (build if args.phase == 'build' else qualify)(args)


if __name__ == '__main__':
    main()
