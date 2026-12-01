"""Qualifier deux instants RIFE en lot 2 contre deux enqueues séquentiels."""

import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np

from justesse_cpu import reference
from qualify_trt import command, digest, write_json
from qualify_trt_linear import bindings, candidate_eligible, layout, metrics, output_groups, pack, unpack
from qualify_trt_rewrite import contract


def compare_instants(serial, batch, oracle, groups, min_psnr=50):
    if serial.shape != oracle.shape or batch.shape != oracle.shape or oracle.ndim != 4 or oracle.shape[0] != 2:
        raise ValueError('deux sorties de même forme attendues')
    base, got = metrics(serial, oracle, groups), metrics(batch, oracle, groups)
    per_instant = []
    for index in range(2):
        m0 = metrics(serial[index:index+1], oracle[index:index+1], groups)
        m1 = metrics(batch[index:index+1], oracle[index:index+1], groups)
        per_instant.append({'serial': m0, 'batch': m1, 'eligible':
                            not m0['nonfinite'] and m0['min_psnr_db'] >= min_psnr and
                            candidate_eligible(m1, m0, min_psnr, groups)})
    eligible = (not base['nonfinite'] and base['min_psnr_db'] >= min_psnr and
                candidate_eligible(got, base, min_psnr, groups) and all(x['eligible'] for x in per_instant))
    return {'serial': base, 'batch': got, 'instants': per_instant,
            'logical_bit_equal': bool(np.array_equal(serial, batch)), 'eligible': bool(eligible)}


def verify_graphs(common, shape, directory, iterations):
    verify = directory / 'verify'
    verify.mkdir(parents=True)
    command([*common, verify, iterations], directory, 'verify')
    return [unpack(np.fromfile(verify / f'{name}.raw', dtype='<f2'), shape, 'hwc8')
            for name in ('serial', 'batch')]


def time_graphs(common, directory, iterations):
    timed = [str(v) for v in (*common, 'timing', iterations)]
    write_json(directory / 'timing.command.json', timed)
    samples = directory / 'times.csv'
    with samples.open('w') as out, (directory / 'timing.log').open('w') as log:
        subprocess.run(timed, cwd=directory, stdout=out, stderr=log, check=True, timeout=300)
    with samples.open() as stream:
        rows = list(csv.DictReader(stream))
    stats = []
    for i, variant in enumerate(('serial2', 'batch2', 'batch2', 'serial2') * 2, 1):
        times = np.array([float(x['ms']) for x in rows if int(x['pass']) == i and x['variant'] == variant])
        if len(times) != iterations or not np.all(np.isfinite(times) & (times > 0)):
            raise RuntimeError('échantillons incomplets')
        p50, p95, p99 = np.quantile(times, (.5, .95, .99))
        stats.append({'pass': i, 'variant': variant, 'p50_ms': float(p50),
                      'p95_ms': float(p95), 'p99_ms': float(p99)})
    write_json(directory / 'abba.json', stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trtexec', 'harness', 'single-model', 'batch-model', 'single-plan', 'single-inspector',
                 'input-a', 'input-b', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=1000)
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    if not 0 < args.iterations <= 10000:
        parser.error('itérations invalides')
    one, two = contract(args.single_model), contract(args.batch_model)
    if one[0][1][0] != 1 or one[1][1][0] != 1 or any(
            b != (a[0], (2, *a[1][1:])) for a, b in zip(one, two)):
        raise RuntimeError('le seul changement de contrat doit être N=2')
    original = bindings(args.single_inspector)
    if any(t['Name'] != value[0] or tuple(t['Dimensions']) != value[1] or layout(t) != 'hwc8'
           for t, value in zip(original, one)):
        raise RuntimeError('moteur unitaire incompatible')
    args.out.mkdir(parents=True)
    write_json(args.out / 'sha256.json', {str(p): digest(p) for p in
               (args.trtexec, args.harness, args.single_model, args.batch_model, args.single_plan,
                args.single_inspector, args.input_a, args.input_b)})
    x = [np.fromfile(p, dtype='<f2').reshape(one[0][1]) for p in (args.input_a, args.input_b)]
    oracle = np.concatenate([reference(args.single_model, v) for v in x])
    batch_input = np.concatenate(x)
    cpu_batch = reference(args.batch_model, batch_input)
    equal = bool(np.allclose(oracle, cpu_batch, atol=2e-5, rtol=1e-4))
    write_json(args.out / 'cpu-equivalence.json', {'pass': equal,
               'max_abs': float(np.max(np.abs(oracle - cpu_batch)))})
    if not equal or not np.isfinite(oracle).all():
        raise RuntimeError('équivalence CPU non vérifiée')
    oracle.astype('<f4').tofile(args.out / 'oracle.f32')
    source = args.out / 'input.hwc8.f16'
    pack(batch_input, 'hwc8').tofile(source)
    plan, report = args.out / 'batch2.plan', args.out / 'layers.json'
    command(['nvidia-smi', '-q'], args.out, 'gpu-before')
    command([args.trtexec, f'--onnx={args.batch_model}', f'--saveEngine={plan}', '--skipInference',
             '--builderOptimizationLevel=5', '--tilingOptimizationLevel=3', '--inputIOFormats=hwc8',
             '--outputIOFormats=hwc8', '--profilingVerbosity=detailed', f'--exportLayerInfo={report}'],
            args.out, 'build')
    if any(t['Name'] != value[0] or tuple(t['Dimensions']) != value[1] or layout(t) != 'hwc8'
           for t, value in zip(bindings(report), two)):
        raise RuntimeError('contrat du moteur batch incompatible')
    common = [args.harness, args.single_plan, plan, source]
    a, b = verify_graphs(common, two[1][1], args.out, args.iterations)
    groups = output_groups(two[1][1][1], True, False)
    parity = compare_instants(a, b, oracle, groups)
    write_json(args.out / 'parity.json', parity)
    if not parity['eligible']:
        raise RuntimeError('lot non admissible : aucun chrono')
    time_graphs(common, args.out, args.iterations)
    command(['nvidia-smi', '-q'], args.out, 'gpu-after')


if __name__ == '__main__':
    main()
