"""TemporalFix S1 demi-taille : production TRT 11.3 CHW vs TRT 11.5 CHW/HWC8.

Lancer sous le verrou GPU. Les deux nouveaux plans, niveau 5/pavage 3,
diffèrent uniquement par leurs bindings. Oracle ORT CPU FP32 par appui,
garde Kirari absolue et relative, puis ABBA x2 par comparaison admissible.
Le coût mesuré exclut colle, blend et conversion de disposition.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from justesse_cpu import fp32
from qualify_trt import command, digest, write_json
from qualify_trt_linear import bindings, candidate_eligible, inputs, layout, metrics, pack, unpack


INPUT = (6, 25, 270, 480)
OUTPUT = (6, 1, 270, 480)
NAMES = ('/conf_head/Concat_output_0', '/conf_head/net/net.2/Conv_output_0')
MIN_PSNR = 45.0
ABBA = ('A', 'B', 'B', 'A') * 2


def logical_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype='<f2').tobytes()).hexdigest()


def logical_output(raw, shape, fmt):
    actual = np.ascontiguousarray(unpack(raw, shape, fmt), dtype='<f2')
    padding = None
    if fmt == 'hwc8':
        n, c, h, w = shape
        physical = raw.reshape(n, h, w, (c + 7) // 8 * 8)
        tail = physical[..., c:]
        # Ces lanes de sortie ne sont pas spécifiées par le contrat logique.
        padding = {'count': tail.size, 'nonfinite': int(np.count_nonzero(~np.isfinite(tail))),
                   'nonzero': int(np.count_nonzero(tail))}
    return actual, padding


def bit_comparison(actual, base):
    changed = int(np.count_nonzero(actual.view('<u2') != base.view('<u2')))
    return {'bit_identical': changed == 0, 'different_f16': changed,
            'actual_sha256': logical_hash(actual), 'base_sha256': logical_hash(base)}


def quality(actual, oracle):
    return {'global': metrics(actual, oracle),
            'supports': [metrics(actual[i:i + 1], oracle[i:i + 1]) for i in range(len(oracle))]}


def eligible(got, base):
    def absolute(m):
        return not m['nonfinite'] and m['min_psnr_db'] >= MIN_PSNR

    current = [got['global'], *got['supports']]
    if not all(absolute(m) for m in current):
        return False
    if base is None:
        return True
    previous = [base['global'], *base['supports']]
    return len(current) == len(previous) and all(absolute(b) and candidate_eligible(a, b, MIN_PSNR)
                                                 for a, b in zip(current, previous))


def check_bindings(inspector, fmt):
    pair = bindings(inspector)
    for tensor, name, shape in zip(pair, NAMES, (INPUT, OUTPUT)):
        if tensor['Name'] != name or tuple(tensor['Dimensions']) != shape or layout(tensor) != fmt:
            raise RuntimeError(f'contrat TensorRT différent : {tensor}')
        if len(tensor['ProfileInfo']) != 1 or tensor['Location'] != 'Device':
            raise RuntimeError('profil unique sur GPU requis')
    p = pair[0]['ProfileInfo'][0]
    if any(tuple(p[k]) != INPUT for k in ('MinShape', 'OptShape', 'MaxShape')):
        raise RuntimeError('forme du profil différente')


def runtime_environment(libdir):
    env = os.environ.copy()
    # Les deux SDK portent les mêmes sonames. Ne jamais charger le plugin
    # 11.5 avec libnvinfer 11.3 (ni l'inverse) à cause du shell appelant.
    env.pop('LD_PRELOAD', None)
    env['LD_LIBRARY_PATH'] = f'{libdir}:/opt/cuda/lib64'
    return env


def runtime_command(cmd, d, name, version, libdir, timeout=900):
    cmd = list(map(str, cmd))
    env = runtime_environment(libdir)
    write_json(d / f'{name}.command.json', cmd)
    write_json(d / f'{name}.runtime.json', {'LD_LIBRARY_PATH': env['LD_LIBRARY_PATH'], 'version': version})
    with (d / f'{name}.log').open('w') as log:
        subprocess.run(cmd, cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)
    # Un plan 11.3 doit rester dans 11.3, pas dans un runtime choisi par LD_LIBRARY_PATH.
    with (d / f'{name}.log').open() as stream:
        banner = ''.join(stream.readline() for _ in range(5))
    if not re.search(rf'\[TensorRT v{version}\]', banner):
        raise RuntimeError(f'runtime inattendu : {banner}')


def build(args, plan):
    d = plan['dir']
    d.mkdir()
    cmd = [args.trt115, f'--onnx={args.model}', '--device=0',
           '--builderOptimizationLevel=5', '--tilingOptimizationLevel=3',
           f'--inputIOFormats={plan["fmt"]}', f'--outputIOFormats={plan["fmt"]}',
           f'--saveEngine={plan["engine"]}', '--profilingVerbosity=detailed',
           f'--exportLayerInfo={d / "build.layers.json"}',
           f'--timingCacheFile={d / "timing.cache"}', '--skipInference']
    runtime_command(cmd, d, 'build', 110500, plan['libdir'])
    check_bindings(d / 'build.layers.json', plan['fmt'])
    if not plan['engine'].stat().st_size:
        raise RuntimeError('plan vide')


def oracle_session(model, threads):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(fp32.promoted_bytes(str(model)), opts,
                                   providers=['CPUExecutionProvider'])
    if session.get_providers() != ['CPUExecutionProvider']:
        raise RuntimeError('oracle CPU seulement')
    if [(i.name, tuple(i.shape), i.type) for i in session.get_inputs()] != [
            (NAMES[0], INPUT, 'tensor(float)')] or [
            (o.name, tuple(o.shape), o.type) for o in session.get_outputs()] != [
            (NAMES[1], OUTPUT, 'tensor(float)')]:
        raise RuntimeError('contrat oracle FP32 différent')
    return session, ort.__version__


def case_data(path):
    logical = next(inputs(INPUT)) if path is None else np.fromfile(path, dtype='<f2').reshape(INPUT)
    if not np.isfinite(logical).all():
        raise RuntimeError(f'entrée non finie : {path}')
    return logical


def prepared_input(logical, fmt, target):
    packed = pack(logical, fmt)
    if fmt == 'hwc8' and np.any(packed[..., logical.shape[1]:].view('<u2')):
        raise RuntimeError('padding HWC8 entrée non nul')
    packed.tofile(target)
    return {'bytes': target.stat().st_size, 'sha256': digest(target), 'layout': fmt}


def inference(plan, path, prepared, d):
    d.mkdir()
    inspector = d / 'layers.json'
    cmd = [plan['trtexec'], f'--loadEngine={plan["engine"]}', '--device=0',
           f'--loadInputs={NAMES[0]}:{path}', '--warmUp=0', '--duration=0', '--iterations=1',
           '--dumpRawBindingsToFile', f'--exportLayerInfo={inspector}']
    runtime_command(cmd, d, 'infer', plan['version'], plan['libdir'])
    check_bindings(inspector, plan['fmt'])
    raw_in, = d.glob('*.input.*.raw')
    raw_out, = d.glob('*.output.*.raw')
    if raw_in.stat().st_size != prepared['bytes'] or digest(raw_in) != prepared['sha256']:
        raise RuntimeError('entrée physique du moteur différente')
    raw_in.unlink()  # copie vérifiée ; les SHA et les entrées canoniques demeurent
    actual, padding = logical_output(np.fromfile(raw_out, dtype='<f2'), OUTPUT, plan['fmt'])
    report = {'input': prepared, 'output_raw_sha256': digest(raw_out),
              'output_raw_bytes': raw_out.stat().st_size, 'output_logical_sha256': logical_hash(actual),
              'padding_output': padding}
    return actual, report


def validate_plans(args, plans, scratch):
    session, ort_version = oracle_session(args.model, args.threads)
    results = {'ort_version': ort_version, 'ort_providers': session.get_providers(), 'cases': []}
    for i, input_path in enumerate([None, *args.input_nchw]):
        d = args.out / f'case-{i}'
        d.mkdir()
        logical = case_data(input_path)
        oracle, = session.run([NAMES[1]], {NAMES[0]: logical.astype(np.float32)})
        if tuple(oracle.shape) != OUTPUT or oracle.dtype != np.float32 or not np.isfinite(oracle).all():
            raise RuntimeError('oracle invalide')
        oracle_file = d / 'oracle.f32'
        oracle.astype('<f4').tofile(oracle_file)
        row = {'label': 'mire-uniforme-20261128' if input_path is None else str(input_path),
               'input_logical_sha256': logical_hash(logical), 'oracle_sha256': digest(oracle_file),
               'plans': {}}
        outputs = {}
        for plan in plans:
            label = plan['label']
            if label != 'production-113' and not plan['engine'].exists():
                build(args, plan)
            physical = scratch / 'input.f16'
            packed_info = prepared_input(logical, plan['fmt'], physical)
            actual, report = inference(plan, physical, packed_info, d / label)
            physical.unlink()
            report['quality'] = quality(actual, oracle)
            base = row['plans'].get('production-113')
            relative = None if base is None else base['quality']
            report['eligible_vs_production'] = eligible(report['quality'], relative)
            if base is not None:
                report['bits_vs_production'] = bit_comparison(actual, outputs['production-113'])
            if label == 'hwc8-115':
                control = row['plans']['chw-115']['quality']
                report['eligible_vs_chw115'] = eligible(report['quality'], control)
                report['bits_vs_chw115'] = bit_comparison(actual, outputs['chw-115'])
            report['eligible'] = report['eligible_vs_production'] and report.get('eligible_vs_chw115', True)
            row['plans'][label] = report
            outputs[label] = actual
            write_json(d / f'{label}.json', report)
            print(i, label, report['eligible'], report['quality']['global'], flush=True)
        results['cases'].append(row)
        results['eligible'] = all(p['eligible'] for c in results['cases'] for p in c['plans'].values())
        write_json(args.out / 'qualification.json', results)
    return results['eligible']


def abba_summary(rows):
    if tuple(r['candidate'] for r in rows) != ABBA:
        raise RuntimeError('séquence ABBA incomplète')
    rounds = []
    for start in (0, 4):
        subset = rows[start:start + 4]
        a, b = (float(np.median([r['p50_ms'] for r in subset if r['candidate'] == kind]))
                for kind in ('A', 'B'))
        rounds.append({'a_p50_ms': a, 'b_p50_ms': b, 'gain_percent': 100 * (1 - b / a)})
    return {'rounds': rounds, 'passes_5pct_both': all(r['gain_percent'] >= 5 for r in rounds)}


def timing(args, left, right, scratch):
    d = args.out / f'abba-{left["label"]}-vs-{right["label"]}'
    d.mkdir()
    logical = case_data(args.input_nchw[-1])
    rows = []
    for i, kind in enumerate(ABBA, 1):
        plan = left if kind == 'A' else right
        physical = scratch / 'input.f16'
        packed_info = prepared_input(logical, plan['fmt'], physical)
        label = f'{i:02d}-{kind}'
        samples = d / f'{label}.times.json'
        cmd = [plan['trtexec'], f'--loadEngine={plan["engine"]}', '--device=0',
               f'--loadInputs={NAMES[0]}:{physical}', '--useCudaGraph',
               '--warmUp=1000', '--duration=0', f'--iterations={args.iterations}',
               '--percentile=50,95,99', f'--exportTimes={samples}']
        runtime_command(cmd, d, label, plan['version'], plan['libdir'])
        if 'Successfully captured CUDA graph' not in (d / f'{label}.log').read_text():
            raise RuntimeError('capture CUDA Graph non attestée ; comparatif invalide')
        physical.unlink()
        v = np.array([s['computeMs'] for s in json.loads(samples.read_text())])
        if len(v) < args.iterations or not np.all(np.isfinite(v) & (v > 0)):
            raise RuntimeError('chrono incomplet')
        p50, p95, p99 = np.quantile(v, [.5, .95, .99])
        rows.append({'candidate': kind, 'plan': plan['label'], 'input': packed_info,
                     'count': len(v), 'p50_ms': float(p50), 'p95_ms': float(p95), 'p99_ms': float(p99)})
        write_json(d / 'abba.json', rows)
    result = abba_summary(rows)
    write_json(d / 'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trt113', 'trt115', 'model', 'witness', 'witness-inspector', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    for name in ('lib113', 'lib115'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--input-nchw', required=True, type=Path, action='append')
    parser.add_argument('--threads', default=2, type=int)
    parser.add_argument('--iterations', default=1000, type=int)
    args = parser.parse_args()
    if args.threads <= 0 or args.iterations <= 0 or len(args.input_nchw) != 2:
        parser.error('deux fenêtres réelles et paramètres positifs requis')
    for key in ('trt113', 'trt115', 'lib113', 'lib115', 'model', 'witness', 'witness_inspector', 'out'):
        setattr(args, key, getattr(args, key).resolve())
    for libdir in (args.lib113, args.lib115):
        if not all((libdir / name).is_file() for name in ('libnvinfer.so.11', 'libnvonnxparser.so.11')):
            parser.error(f'SDK TensorRT incomplet : {libdir}')
    args.input_nchw = [p.resolve() for p in args.input_nchw]
    if len(set(args.input_nchw)) != 2 or any(p.stat().st_size != 2 * int(np.prod(INPUT)) for p in args.input_nchw):
        parser.error('deux fenêtres FP16 NCHW distinctes de taille exacte requises')
    check_bindings(args.witness_inspector, 'chw')
    args.out.mkdir(parents=True)
    identity = {str(p): digest(p) for p in (args.trt113, args.trt115, args.model, args.witness,
                                            args.witness_inspector, *args.input_nchw)}
    write_json(args.out / 'sha256.json', identity)
    command(['git', '-C', str(Path(__file__).resolve().parents[3]), 'rev-parse', 'HEAD'], args.out, 'commit')
    for binary, libdir, label in ((args.trt113, args.lib113, '113'), (args.trt115, args.lib115, '115')):
        with (args.out / f'trtexec-{label}-libs.log').open('w') as log:
            subprocess.run(['ldd', str(binary)], env=runtime_environment(libdir), stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=30)
    plans = [{'label': 'production-113', 'fmt': 'chw', 'engine': args.witness,
              'trtexec': args.trt113, 'version': 110300, 'libdir': args.lib113}]
    for fmt in ('chw', 'hwc8'):
        label = f'{fmt}-115'
        d = args.out / label
        plans.append({'label': label, 'fmt': fmt, 'engine': d / 'model.plan', 'dir': d,
                      'trtexec': args.trt115, 'version': 110500, 'libdir': args.lib115})
    command(['nvidia-smi', '-q'], args.out, 'gpu-before')
    with (args.out / 'gpu.csv').open('w') as stream, tempfile.TemporaryDirectory(dir=args.out) as tmp:
        sampler = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,'
                                    'power.draw,memory.used,utilization.gpu', '--format=csv', '-lms', '250'],
                                   stdout=stream, stderr=subprocess.STDOUT)
        try:
            scratch = Path(tmp)
            green = validate_plans(args, plans, scratch)
            write_json(args.out / 'plans.sha256.json', {p['label']: digest(p['engine']) for p in plans})
            decision = {'eligible': green, 'timings': {}, 'scope': 'tête seule, aucune promotion'}
            write_json(args.out / 'decision.json', decision)
            if green:
                for left, right in zip(plans, plans[1:]):
                    result = timing(args, left, right, scratch)
                    decision['timings'][right['label']] = result
                    write_json(args.out / 'decision.json', decision)
            else:
                print('Garde rouge ; aucun ABBA.', flush=True)
        finally:
            sampler.terminate()
            sampler.wait()
            command(['nvidia-smi', '-q'], args.out, 'gpu-after')


if __name__ == '__main__':
    main()
