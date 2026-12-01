"""Comparer deux graphes FP16 de même contrat, d'abord en justesse puis en GPU."""

import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np
import onnx

from justesse_cpu import reference
from qualify_trt import command, digest, write_json
from qualify_trt_linear import (abba, baseline_pairs, bindings, case_inputs, layout, output_groups,
                                validate_candidate)


def tensor_shape(value):
    shape = tuple(d.dim_value for d in value.type.tensor_type.shape.dim)
    if len(shape) != 4 or min(shape) <= 0 or value.type.tensor_type.elem_type != onnx.TensorProto.FLOAT16:
        raise ValueError('tenseur fixe NCHW FP16 requis')
    return shape


def contract(path):
    model = onnx.shape_inference.infer_shapes(onnx.load(path))
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise ValueError('une entrée et une sortie requises')
    return [(v.name, tensor_shape(v)) for v in (*model.graph.input, *model.graph.output)]


def cpu_proof(args, input_shape):
    if args.model == args.rewrite:
        write_json(args.out / 'cpu-equivalence.json', {'equal_graph_sha256': digest(args.model)})
        return
    rows = []
    for i, value in enumerate(case_inputs(input_shape, args.input_nchw)):
        base, changed = reference(args.model, value), reference(args.rewrite, value)
        if base.shape != changed.shape or not np.isfinite(base).all() or not np.isfinite(changed).all():
            raise RuntimeError('réécriture : forme ou valeurs invalides')
        delta = np.abs(base - changed)
        equal = bool(np.allclose(base, changed, rtol=1e-4, atol=2e-5))
        rows.append({'case': i, 'max_abs': float(delta.max()), 'mean_abs': float(delta.mean()),
                     'p99_abs': float(np.quantile(delta, .99)), 'pass': equal})
        write_json(args.out / 'cpu-equivalence.json', rows)
        print('équivalence CPU', rows[-1], flush=True)
        if not equal:
            raise RuntimeError('réécriture mathématique non vérifiée')


def build(args, name, model, route=None):
    directory = args.out / name
    directory.mkdir()
    plan, report = directory / 'model.plan', directory / 'layers.json'
    cmd = [args.trtexec, f'--onnx={model}', f'--saveEngine={plan}', '--skipInference',
             f'--builderOptimizationLevel={args.builder_level}', f'--tilingOptimizationLevel={args.tiling_level}',
             f'--inputIOFormats={args.input_layout}', f'--outputIOFormats={args.output_layout}',
             '--profilingVerbosity=detailed', f'--exportLayerInfo={report}']
    if route:
        cmd.append(f'--setBuildRoute={route}')
    command(cmd, directory, 'build')
    return plan, check_bindings(args, model, report)


def check_bindings(args, model, report):
    tensors = bindings(report)
    for actual, expected, fmt in zip(tensors, contract(model), (args.input_layout, args.output_layout)):
        if actual['Name'] != expected[0] or tuple(actual['Dimensions']) != expected[1] or layout(actual) != fmt:
            raise RuntimeError(f'contrat TensorRT modifié : {report}')
    return tensors


def reuse_plan(args, previous, name, model, route=None):
    previous = previous.resolve()
    hashes = json.loads((previous / 'sha256.json').read_text())
    for path in (args.trtexec, model):
        if hashes.get(str(path)) != digest(path):
            raise RuntimeError(f'identité de référence incompatible : {path}')
    folder = previous / name
    command_line = json.loads((folder / 'build.command.json').read_text())
    for flag in (f'--builderOptimizationLevel={args.builder_level}',
                 f'--tilingOptimizationLevel={args.tiling_level}'):
        if flag not in command_line:
            raise RuntimeError('profil du plan de référence incompatible')
    if [flag for flag in command_line if flag.startswith('--setBuildRoute=')] != ([f'--setBuildRoute={route}'] if route else []):
        raise RuntimeError('route du plan incompatible')
    plan = folder / 'model.plan'
    write_json(args.out / f'{name}-reused.json', {'plan': str(plan), 'sha256': digest(plan)})
    return plan, check_bindings(args, model, folder / 'layers.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trtexec', 'model', 'rewrite', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--input-nchw', type=Path, action='append', required=True)
    parser.add_argument('--builder-level', type=int, choices=range(6), default=5)
    parser.add_argument('--tiling-level', type=int, choices=range(4), default=3)
    parser.add_argument('--candidate-builder-level', type=int, choices=range(6))
    parser.add_argument('--candidate-tiling-level', type=int, choices=range(4))
    parser.add_argument('--input-layout', choices=('chw', 'hwc8', 'hwc'), default='chw')
    parser.add_argument('--output-layout', choices=('chw', 'hwc8', 'hwc'), default='chw')
    parser.add_argument('--candidate-output-layout', choices=('chw', 'hwc8', 'hwc'))
    parser.add_argument('--min-psnr', type=float, default=50)
    parser.add_argument('--rife-roles', action='store_true', help='52 canaux flot/masque/traits')
    parser.add_argument('--iterations', type=int, default=1000)
    parser.add_argument('--candidate-route', help='route de construction explicite du candidat seul')
    parser.add_argument('--baseline-from', type=Path, help='reprendre le plan original du banc précédent')
    parser.add_argument('--candidate-from', type=Path, help='reprendre le plan candidat du banc précédent')
    parser.add_argument('--build-only', action='store_true', help='construire et inspecter, sans chronométrage de qualification')
    args = parser.parse_args()
    for name in ('trtexec', 'model', 'rewrite', 'out'):
        setattr(args, name, getattr(args, name).resolve())
    args.input_nchw = [p.resolve() for p in args.input_nchw]
    if contract(args.model) != contract(args.rewrite):
        raise RuntimeError('la réécriture change le contrat du graphe')
    (args.input_name, input_shape), (args.output_name, output_shape) = contract(args.model)
    args.groups = output_groups(output_shape[1], args.rife_roles, not args.rife_roles)
    args.out.mkdir(parents=True)
    write_json(args.out / 'sha256.json', {str(p): digest(p) for p in
               [args.trtexec, args.model, args.rewrite, *args.input_nchw]})
    command(['nvidia-smi'], args.out, 'gpu-before')
    cpu_proof(args, input_shape)
    args.baseline, original = (reuse_plan(args, args.baseline_from, 'original', args.model) if args.baseline_from
                               else build(args, 'original', args.model))
    candidate_args = copy(args)
    if args.candidate_output_layout:
        candidate_args.output_layout = args.candidate_output_layout
    if args.candidate_builder_level is not None:
        candidate_args.builder_level = args.candidate_builder_level
    if args.candidate_tiling_level is not None:
        candidate_args.tiling_level = args.candidate_tiling_level
    candidate, _ = (reuse_plan(candidate_args, args.candidate_from, 'rewrite', args.rewrite, args.candidate_route)
                    if args.candidate_from else build(candidate_args, 'rewrite', args.rewrite, args.candidate_route))
    if args.build_only:
        return
    pairs = baseline_pairs(args, input_shape, output_shape)
    if not validate_candidate(candidate_args, candidate, 'rewrite', pairs, output_shape, original,
                              allow_output_layout=args.candidate_output_layout is not None):
        raise RuntimeError('candidat non admissible : aucun chrono')
    abba(args, pairs[-1], candidate)
    command(['nvidia-smi'], args.out, 'gpu-after')


if __name__ == '__main__':
    main()
