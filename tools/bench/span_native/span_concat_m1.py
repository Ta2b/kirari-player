"""Campagne SPAN Balanced M1 (préparée statiquement, à exécuter sous verrou GPU).

Le seul facteur de recherche est la route concat/formats de TRT 11.5. La qualité
est jugée à crête 1 par canal RGB avant les chronos indépendants. Les bruts sont
volumineux : préférer un dossier /tmp et déplacer seulement les preuves utiles.
"""

import argparse
from pathlib import Path
import json
import math
import shutil
import subprocess

import numpy as np

from justesse_cpu import reference
from qualify_trt import command, digest, write_json
from qualify_trt_linear import bindings, candidate_eligible, infer, layout


ROUTE = '-concat_elim:shared_prefix=[-1|1|2] -formats:concat_cop=[off|on] -peep:keep_concat=[on|off]'
RGB = ((0, 1), (1, 2), (2, 3))


def inspect(report):
    data = json.loads(report.read_text())
    layers = data['Layers']
    copies = []
    for layer in layers:
        kind = layer.get('LayerType')
        if kind not in ('Reformat', 'Copy', 'Concatenation', 'Concat') and layer.get('Origin') != 'CONCAT':
            continue
        inputs, outputs = layer.get('Inputs', []), layer.get('Outputs', [])
        sizes = [math.prod(t['Dimensions']) * 2 for t in inputs
                 if t.get('Datatype') == 'Half' and all(isinstance(x, int) and x > 0 for x in t['Dimensions'])]
        copies.append({'name': layer['Name'], 'type': kind, 'origin': layer.get('Origin'),
                       'metadata': layer.get('Metadata'), 'inputs': inputs, 'outputs': outputs,
                       'logical_input_bytes': sum(sizes)})
    concat = [c for c in copies if c['origin'] == 'CONCAT' or c['type'] in ('Concatenation', 'Concat')]
    return {'copies': copies, 'concat': concat, 'concat_logical_input_bytes': sum(c['logical_input_bytes'] for c in concat),
            'layer_types': {k: sum(x.get('LayerType') == k for x in layers)
                            for k in sorted({x.get('LayerType', 'unknown') for x in layers})},
            'tactics': [[x.get('Name'), x.get('TacticName'), x.get('TacticValue')] for x in layers],
            'io': data.get('I/O Tensors')}


def copy_signature(report):
    return [(x['type'], x['origin'], [(t['Name'], t.get('Dimensions'), t.get('Format')) for t in x['inputs']],
             [(t['Name'], t.get('Dimensions'), t.get('Format')) for t in x['outputs']]) for x in report['copies']]


def opaque_compiler(report):
    return bool({'kgen', 'correlation'} & report['layer_types'].keys())


def contract(report, height, width):
    inp, out = bindings(report)
    if (inp['Name'], out['Name']) != ('input', 'output') or layout(inp) != 'chw' or layout(out) != 'chw':
        raise RuntimeError('bindings RGB linéaires nommés input/output requis')
    if inp['Dimensions'] != [1, 3, height, width] or out['Dimensions'] != [1, 3, 2*height, 2*width]:
        raise RuntimeError('dimensions des bindings non conformes')
    return inp, out


def mire(height, width):
    """Mire RGB domaine image, traits 1 px, aplats, rampe et alternance isoluma BT.709."""
    y, x = np.indices((height, width), dtype=np.int32)
    rgb = np.stack([x / max(1, width-1), y / max(1, height-1), ((x//16+y//16)%2)*.75+.125]).astype(np.float32)
    rgb[:, y < height//4] = .05
    rgb[:, (y < height//4) & (x % 7 == 0)] = .95
    rgb[:, (y > 3*height//4) & ((x+y) % 11 == 0)] = np.array([[1.], [.05], [.8]])
    rgb[:, height//2-2:height//2+2, :] = np.array([.6, .15, .1])[:, None, None]
    lower = y >= 7*height//8
    rgb[:, lower & ((x//3) % 2 == 0)] = np.array([[1.], [0.], [0.]])
    rgb[:, lower & ((x//3) % 2 == 1)] = np.array([[0.], [.2126/.7152], [0.]])
    return rgb[None].astype('<f2')


def metrics(actual, oracle):
    delta = actual.astype(np.float64) - oracle
    nonfinite = int(np.count_nonzero(~np.isfinite(delta)))
    if nonfinite:
        return {'nonfinite': nonfinite, 'min_psnr_db': -1.}
    absolute = np.abs(delta)
    channel_mse = np.mean(delta ** 2, axis=(0, 2, 3))
    psnr = (-10 * np.log10(np.maximum(channel_mse, 1e-30))).tolist()
    return {'nonfinite': 0, 'min_psnr_db': min(psnr), 'psnr_per_role_db': psnr,
            'max_abs': float(absolute.max()), 'p99_abs': float(np.quantile(absolute, .99)),
            'max_abs_per_role': [float(absolute[:, c].max()) for c in range(3)],
            'p99_abs_per_role': [float(np.quantile(absolute[:, c], .99)) for c in range(3)]}


def time_plan(args, plan, pair, label, iterations):
    times = args.out / f'{label}.times.json'
    command([args.trtexec, f'--loadEngine={plan}', f'--loadInputs=input:{pair["input"]}',
             '--useCudaGraph', '--noDataTransfers', '--warmUp=1000', '--duration=0',
             f'--iterations={iterations}', '--percentile=50,95,99', f'--exportTimes={times}'], args.out, label)
    values = np.array([r['computeMs'] for r in json.loads(times.read_text())])
    if len(values) < iterations or not np.all(np.isfinite(values) & (values > 0)):
        raise RuntimeError(f'chronos invalides {label}')
    p50, p95, p99 = np.quantile(values, [.5, .95, .99])
    return {'label': label, 'count': int(len(values)), 'p50_ms': float(p50), 'p95_ms': float(p95), 'p99_ms': float(p99)}


def campaign(args):
    identity = {'files': {str(p): digest(p) for p in (args.trtexec, args.model, args.real)},
                'height': args.height, 'width': args.width, 'builder_level': args.builder_level,
                'tiling_level': args.tiling_level, 'route': ROUTE}
    if args.search == 'full':
        prior = json.loads((args.prior / 'decision.json').read_text())
        if not prior.get('extension_justified'):
            raise RuntimeError('extension refusée : aucun changement/gain documenté en fast')
        previous = json.loads((args.prior / 'identity.json').read_text())
        if previous != identity:
            raise RuntimeError('extension de recherche : identité du témoin modifiée')
    write_json(args.out / 'identity.json', identity)
    output_shape = (1, 3, 2*args.height, 2*args.width)
    args.input_name, args.output_layout = 'input', 'chw'
    args.baseline = args.out / 'baseline.plan'
    report = args.out / 'baseline.layers.json'
    build = [args.trtexec, f'--onnx={args.model}', f'--builderOptimizationLevel={args.builder_level}',
             f'--tilingOptimizationLevel={args.tiling_level}', '--inputIOFormats=chw', '--outputIOFormats=chw',
             '--profilingVerbosity=detailed']
    if args.search == 'fast':
        command([*build, f'--saveEngine={args.baseline}', f'--exportLayerInfo={report}',
                 f'--timingCacheFile={args.out / "baseline.cache"}', '--skipInference'], args.out, 'baseline-build', timeout=1800)
    else:
        for name in ('baseline.plan', 'baseline.layers.json', 'baseline-build.log', 'baseline-build.command.json'):
            shutil.copy2(args.prior / name, args.out / name)
    if 'TensorRT v110500' not in (args.out / 'baseline-build.log').read_text():
        raise RuntimeError('runtime 11.5 non attesté')
    base_binding = contract(report, args.height, args.width)
    base_inspection = inspect(report)
    write_json(args.out / 'baseline-inspection.json', base_inspection)
    if not base_inspection['concat']:
        write_json(args.out / 'decision.json', {'extension_justified': False, 'reason': 'concat matérielle non attestée'})
        return

    real = np.fromfile(args.real, dtype='<f2').reshape(1, 3, args.height, args.width)
    if not np.isfinite(real).all() or real.min() < -.01 or real.max() > 1.01:
        raise RuntimeError('entrée RGB réelle invalide')
    pairs = []
    # La dernière entrée est le vrai clip utilisé dans tous les chronos.
    for i, value in enumerate((mire(args.height, args.width), real)):
        d = args.out / f'pair-{i}'
        d.mkdir()
        source, expected = d / 'input.f16', d / 'reference.f16'
        value.tofile(source)
        oracle = reference(args.model, value)
        if oracle.shape != output_shape or not np.isfinite(oracle).all():
            raise RuntimeError('oracle FP32 invalide')
        oracle.astype('<f4').tofile(d / 'oracle.f32')
        rounded = oracle.astype('<f2')
        rounded.tofile(expected)
        if args.search == 'full':
            for name in ('input.f16', 'reference.f16', 'oracle.f32'):
                if digest(d / name) != digest(args.prior / d.name / name):
                    raise RuntimeError(f'extension : données indépendantes modifiées ({d.name}/{name})')
        pair = {'input': source, 'ref_half': expected, 'oracle': oracle, 'dir': d}
        witness = infer(args, args.baseline, pair, output_shape, d / 'baseline')
        pair['metrics'] = metrics(witness, oracle)
        pair['witness'] = witness
        pair['rounded_max'] = float(np.max(np.abs(witness.astype(np.float32)-rounded.astype(np.float32))))
        write_json(d / 'baseline.json', pair['metrics'])
        if pair['metrics']['nonfinite'] or pair['metrics']['min_psnr_db'] < 55:
            raise RuntimeError('témoin hors garde SPAN RGB 55 dB')
        pairs.append(pair)

    max_error = max(p['rounded_max'] for p in pairs)
    threshold = max_error + max(.002, .1*max_error)
    write_json(args.out / 'tuning-threshold.json', {'baseline_max': max_error, 'threshold': threshold})
    tuner = [*build, f'--tuneBuildRoutes={ROUTE}', f'--tuningSearch={args.search}',
             f'--tuningTimeOut={args.tuning_timeout}', '--saveAllEngines', f'--saveEngine={args.out / "tuned.plan"}',
             f'--tuningCacheFile={args.out / "tuning.json"}', '--accuracyAlgorithm=lInf', f'--accuracyThreshold={threshold}',
             '--useCudaGraph', '--noDataTransfers', '--warmUp=500', '--duration=0', '--iterations=100']
    for i, p in enumerate(pairs):
        tuner += [f'--refPair={i}', f'--loadInputs=input:{p["input"]}', f'--loadRefOutputs=output:{p["ref_half"]}']
    # Extension par --continue dans un dossier séparé : ne pas reconstruire les cinq routes
    # déjà présentes. Conserver exactement leur identité et refuser un écrasement silencieux.
    prior_plans = {}
    if args.search == 'full':
        for path in (args.prior / 'tuning.json', *args.prior.glob('tuned.plan*')):
            if path.is_file():
                shutil.copy2(path, args.out / path.name)
                if path.name.startswith('tuned.plan.iter'):
                    prior_plans[path.name] = digest(path)
        tuner.append('--continue')
    command(tuner, args.out, 'tuner', timeout=args.tuning_timeout + 180)
    if any(digest(args.out / name) != sha for name, sha in prior_plans.items()):
        raise RuntimeError('extension : plan fast écrasé')
    records = [json.loads(line) for line in (args.out / 'tuning.json').read_text().splitlines() if line.strip()]
    route_count = len({r['build_route'] for r in records if 'iter' in r and 'build_route' in r})
    expected_routes = 5 if args.search == 'fast' else 12
    complete = route_count == expected_routes
    write_json(args.out / 'route-count.json', {'recorded': route_count, 'expected': expected_routes, 'complete': complete})
    outcomes = []
    base_time = time_plan(args, args.baseline, pairs[-1], 'prescreen-base', 100)
    for record in records:
        if 'iter' not in record:
            continue
        plan = args.out / f'tuned.plan.iter{record["iter"]}'
        label = f'route-{record["iter"]:02d}'
        if not plan.is_file():
            outcomes.append({'label': label, 'eligible': False, 'error': 'plan absent', 'record': record})
            continue
        d = args.out / label
        d.mkdir()
        row = {'label': label, 'route': record.get('build_route'), 'eligible': True, 'plan': str(plan), 'sha256': digest(plan)}
        try:
            for i, pair in enumerate(pairs):
                actual = infer(args, plan, pair, output_shape, d / f'pair-{i}', d / 'layers.json' if i == 0 else None)
                got = metrics(actual, pair['oracle'])
                got['eligible'] = candidate_eligible(got, pair['metrics'], 55, RGB)
                got['bit_identical'] = bool(np.array_equal(actual.view(np.uint16), pair['witness'].view(np.uint16)))
                row['eligible'] &= got['eligible']
                write_json(d / f'pair-{i}.json', got)
            observed = contract(d / 'layers.json', args.height, args.width)
            if observed != base_binding:
                raise RuntimeError('bindings modifiés')
            observed_inspection = inspect(d / 'layers.json')
            write_json(d / 'inspection.json', observed_inspection)
            row['copy_representation_opaque'] = opaque_compiler(observed_inspection)
            row['copies_changed'] = (not row['copy_representation_opaque'] and
                                     copy_signature(observed_inspection) != copy_signature(base_inspection))
            row['tactics_changed'] = observed_inspection['tactics'] != base_inspection['tactics']
            if row['eligible']:
                row['prescreen'] = time_plan(args, plan, pairs[-1], f'prescreen-{label}', 100)
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            row.update(eligible=False, error=str(exc))
        outcomes.append(row)
        write_json(args.out / 'routes.json', outcomes)
    admissible = [r for r in outcomes if r['eligible'] and 'prescreen' in r]
    if not admissible:
        write_json(args.out / 'decision.json', {'extension_justified': False, 'reason': 'aucun candidat admissible'})
        return
    best = min(admissible, key=lambda x: x['prescreen']['p50_ms'])
    mechanism = any(r['copies_changed'] for r in admissible)
    prescreen_gain = best['prescreen']['p50_ms'] < .95*base_time['p50_ms']
    if not mechanism and not prescreen_gain:
        write_json(args.out / 'decision.json', {'extension_justified': False, 'reason': 'aucune différence concat ou gain de présélection', 'base': base_time, 'best': best})
        return
    results = []
    for i, name in enumerate(('base', 'candidate', 'candidate', 'base')*3, 1):
        plan = args.baseline if name == 'base' else Path(best['plan'])
        row = time_plan(args, plan, pairs[-1], f'abba-{i:02d}-{name}', args.iterations)
        row['variant'] = name
        results.append(row)
        write_json(args.out / 'abba.json', results)
    a = [r['p50_ms'] for r in results if r['variant'] == 'base']
    b = [r['p50_ms'] for r in results if r['variant'] == 'candidate']
    gain = float(np.median(a)-np.median(b))
    strong = bool(gain > 2*max(np.ptp(a), np.ptp(b)) and all(np.median(a[i:i+2]) > np.median(b[i:i+2]) for i in (0, 2, 4)))
    tails_ok = all(np.median([r[key] for r in results if r['variant'] == 'candidate']) <=
                   max(r[key] for r in results if r['variant'] == 'base') for key in ('p95_ms', 'p99_ms'))
    write_json(args.out / 'decision.json', {'extension_justified': bool(complete and (mechanism or (strong and tails_ok))),
               'copy_change': mechanism, 'complete_routes': complete, 'robust_p50_only': strong, 'tails_ok': bool(tails_ok),
               'gain_ms': gain, 'baseline_prescreen': base_time, 'best': best,
               'quality_scope': '2 entrées, RGB FP32 crête 1 ; chaîne et qualité temporelle non qualifiées'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('trtexec', 'model', 'real', 'out'):
        p.add_argument(f'--{name}', type=Path, required=True)
    p.add_argument('--height', type=int, choices=(720, 1080), default=1080)
    p.add_argument('--builder-level', type=int, choices=(3, 5), default=5)
    p.add_argument('--tiling-level', type=int, choices=(0, 3), default=3)
    p.add_argument('--search', choices=('fast', 'full'), default='fast')
    p.add_argument('--prior', type=Path, help='lot fast admissible obligatoire pour full')
    p.add_argument('--iterations', type=int, default=300)
    p.add_argument('--tuning-timeout', type=int, default=1500)
    args = p.parse_args()
    args.width = 1920 if args.height == 1080 else 1280
    if (args.builder_level, args.tiling_level) not in ((5, 3), (3, 0)):
        p.error('preset 5/3 ou 3/0 requis')
    if args.search == 'full' and args.prior is None:
        p.error('full exige un fast préalable motivé')
    if args.iterations < 100 or args.tuning_timeout < 60:
        p.error('100 mesures/60 s au minimum')
    for name in ('trtexec', 'model', 'real', 'out'):
        setattr(args, name, getattr(args, name).resolve())
    if args.prior is not None:
        args.prior = args.prior.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    command(['nvidia-smi', '-q'], args.out, 'gpu-before')
    with (args.out / 'gpu.csv').open('w') as stream:
        sampler = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,utilization.gpu',
                                    '--format=csv', '-lms', '250'], stdout=stream, stderr=subprocess.STDOUT)
        try:
            campaign(args)
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
            command(['nvidia-smi', '-q'], args.out, 'gpu-after')


if __name__ == '__main__':
    main()
