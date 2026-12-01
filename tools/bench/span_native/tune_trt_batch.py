"""Chercher une route TensorRT N=2 admissible contre deux enqueues N=1.

Le témoin du filtre est constitué des sorties séquentielles, non du plan N=2
initial (qui peut avoir été rejeté). Chaque instant et chaque rôle doit passer
la garde indépendante avant toute mesure de qualification du candidat.
"""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from justesse_cpu import reference
from qualify_trt import command, digest, write_json
from qualify_trt_batch import compare_instants, time_graphs, verify_graphs
from qualify_trt_linear import (bindings, infer, inputs, layout, output_groups, pack, prescreen,
                                require_layout_filter_proof, saved_routes, tune)
from qualify_trt_rewrite import contract


def check_bindings(report, expected):
    if any(t['Name'] != value[0] or tuple(t['Dimensions']) != value[1] or layout(t) != 'hwc8'
           for t, value in zip(bindings(report), expected, strict=True)):
        raise RuntimeError('contrat du moteur incompatible')


def witnesses(args, one, two):
    real = np.concatenate([np.fromfile(p, dtype='<f2').reshape(one[0][1])
                           for p in (args.input_a, args.input_b)])
    pairs = []
    for i, value in enumerate((next(inputs(two[0][1])), real)):
        directory = args.out / f'pair-{i}'
        directory.mkdir()
        oracle = np.concatenate([reference(args.single_model, value[n:n+1]) for n in range(2)])
        batched = reference(args.batch_model, value)
        if oracle.shape != two[1][1] or not np.isfinite(oracle).all() or not np.allclose(
                oracle, batched, atol=2e-5, rtol=1e-4):
            raise RuntimeError('équivalence CPU du lot non vérifiée')
        source, ref_half = directory / 'input.f16', directory / 'reference.f16'
        pack(value, 'hwc8').tofile(source)
        rounded = oracle.astype('<f2')
        pack(rounded, 'chw').tofile(ref_half)  # filtre HWC8 corrigé : référence logique
        oracle.astype('<f4').tofile(directory / 'oracle.f32')
        common = [args.harness, args.single_plan, args.initial_batch_plan, source]
        serial, initial = verify_graphs(common, two[1][1], directory, 1)
        proof = compare_instants(serial, initial, oracle, args.groups)
        write_json(directory / 'initial-parity.json', proof)
        if proof['serial']['nonfinite'] or proof['serial']['min_psnr_db'] < args.min_psnr:
            raise RuntimeError('témoin série hors seuil')
        pairs.append({'input': source, 'ref_half': ref_half, 'oracle': oracle, 'serial': serial,
                      'rounded_max': float(np.max(np.abs(serial.astype(np.float32) - rounded.astype(np.float32))))})
    return pairs


def select(args, pairs, two):
    records = [json.loads(line) for line in (args.out / 'tuning.json').read_text().splitlines() if line.strip()]
    outcomes = []
    for record in saved_routes(args.out, records):
        label = f"route-{record['iter']:02d}"
        plan = args.out / f"tuned.plan.iter{record['iter']}"
        directory = args.out / 'candidates' / label
        directory.mkdir(parents=True)
        outcome = {'label': label, 'route': record['build_route'], 'plan': str(plan), 'sha256': digest(plan),
                   'eligible': False}
        try:
            proofs = []
            for i, pair in enumerate(pairs):
                report = directory / 'layers.json' if i == 0 else None
                actual = infer(args, plan, pair, two[1][1], directory / f'pair-{i}', report)
                proof = compare_instants(pair['serial'], actual, pair['oracle'], args.groups)
                write_json(directory / f'pair-{i}.json', proof)
                proofs.append(proof)
            check_bindings(directory / 'layers.json', two)
            outcome['eligible'] = all(p['eligible'] for p in proofs)
            if outcome['eligible']:
                outcome['prescreen_ms'] = prescreen(args, plan, pairs[-1], label)
        except (subprocess.SubprocessError, OSError, ValueError, RuntimeError) as error:
            outcome['eligible'] = False
            outcome['error'] = str(error)
        outcomes.append(outcome)
        write_json(args.out / 'candidate-validation.json', outcomes)
        print(outcome, flush=True)
    good = [r for r in outcomes if r['eligible']]
    best = min(good, key=lambda r: r['prescreen_ms']) if good else None
    write_json(args.out / 'selected.json', best)
    if not best:
        raise RuntimeError('aucune route admissible contre le témoin série')
    return Path(best['plan'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trtexec', 'harness', 'single-model', 'batch-model', 'single-plan', 'single-inspector',
                 'initial-batch-plan', 'initial-batch-inspector', 'input-a', 'input-b', 'layout-aware-filter', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--route', required=True)
    parser.add_argument('--builder-level', type=int, choices=range(6), default=5)
    parser.add_argument('--tiling-level', type=int, choices=range(4), default=3)
    parser.add_argument('--search', choices=('fast', 'mixed', 'full'), default='full')
    parser.add_argument('--tuning-timeout', type=int, default=420)
    parser.add_argument('--iterations', type=int, default=1000)
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    if min(args.iterations, args.tuning_timeout) <= 0 or args.iterations > 10000:
        parser.error('délais ou itérations invalides')
    require_layout_filter_proof(args.trtexec, args.layout_aware_filter)
    one, two = contract(args.single_model), contract(args.batch_model)
    if any(a[1][0] != 1 or b != (a[0], (2, *a[1][1:])) for a, b in zip(one, two, strict=True)):
        raise RuntimeError('le seul changement de contrat doit être N=2')
    check_bindings(args.single_inspector, one)
    check_bindings(args.initial_batch_inspector, two)
    args.model = args.batch_model
    args.input_name, args.output_name = (v[0] for v in two)
    args.input_layout = args.output_layout = 'hwc8'
    args.groups = output_groups(two[1][1][1], True, False)
    args.min_psnr = 50
    args.out.mkdir(parents=True)
    write_json(args.out / 'sha256.json', {str(p): digest(p) for p in (
        args.trtexec, args.harness, args.single_model, args.batch_model, args.single_plan,
        args.single_inspector, args.initial_batch_plan, args.initial_batch_inspector,
        args.input_a, args.input_b, args.layout_aware_filter)})
    command(['nvidia-smi', '-q'], args.out, 'gpu-before')
    with (args.out / 'gpu.csv').open('w') as stream:
        sampler = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,'
                                    'power.draw,memory.used,utilization.gpu', '--format=csv', '-lms', '250'],
                                   stdout=stream, stderr=subprocess.STDOUT)
        try:
            pairs = witnesses(args, one, two)
            try:
                tune(args, pairs)
            except subprocess.CalledProcessError:
                # Un filtre peut rejeter une route après l'écriture de son plan ; l'oracle externe décide.
                if not (args.out / 'tuning.json').is_file():
                    raise
            selected = select(args, pairs, two)
            pair = pairs[-1]
            common = [args.harness, args.single_plan, selected, pair['input']]
            a, b = verify_graphs(common, two[1][1], args.out, args.iterations)
            if not np.array_equal(a, pair['serial']):
                raise RuntimeError('le témoin série a changé pendant la qualification')
            final = compare_instants(a, b, pair['oracle'], args.groups)
            write_json(args.out / 'parity.json', final)
            if not final['eligible']:
                raise RuntimeError('rejeu CUDA Graph hors garde : aucun chrono')
            time_graphs(common, args.out, args.iterations)
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
            command(['nvidia-smi', '-q'], args.out, 'gpu-after')


if __name__ == '__main__':
    main()
