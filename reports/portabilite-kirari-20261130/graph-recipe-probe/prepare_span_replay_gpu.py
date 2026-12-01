#!/usr/bin/env python3
"""Prépare un rejeu par bandes entier avec ses poids OIHW et l'oracle RGB indépendant."""

import argparse
import json
from pathlib import Path

import numpy as np

from span_replay_oracle import FLOAT32, digest, load_fixture, recipe, require, verify_row_lifetimes
from span_vertical_recipe import validate


def capture_plan(recipe_file, trace_file, model, height, width, band):
    receipt = json.loads(recipe_file.read_text())
    trace_sha256 = digest(trace_file)
    require(receipt['trace_sha256'] == trace_sha256 and receipt['model_sha256'] == model['sha256']
            and receipt['shape_hwc'] == [height, width, 64] and band == 128,
            'Recette CUDA, modèle ou dimensions incompatibles')
    graph_id = min(map(int, receipt['mappings']))
    capture, = (entry for entry in map(json.loads, trace_file.read_text().splitlines()) if entry['id'] == graph_id)
    expected = receipt['dispatches']
    matched = validate(expected, capture)
    require(matched == receipt['mappings'][str(graph_id)], 'Correspondance de capture différente')
    by_id = dict(zip(matched, expected, strict=True))
    children = {edge[0]: edge[1] for edge in capture['edges']}
    root, = set(by_id) - set(children.values())
    ordered = []
    node = root
    while node is not None:
        ordered.append(by_id[node])
        node = children.get(node)
    require(len(ordered) == len(expected), 'Rejeu de capture incomplet')
    proof = {'graph': graph_id, 'trace_sha256': trace_sha256, 'recipe_sha256': digest(recipe_file),
             'node_order': list(by_id)}
    return ordered, proof


def prepare(folder, *, height=63, width=67, band=28, capture=None, mlir=False):
    model, layers, frame, reference = load_fixture(height, width)
    plan, capture_proof = capture_plan(*capture, model, height, width, band) if capture else (recipe(height, band, width), None)
    verify_row_lifetimes(plan, height)
    folder.mkdir()
    views = {}
    dispatches = []

    def store(name, value, dtype='<f4'):
        path = folder / f'{name}.raw'
        np.ascontiguousarray(value, dtype=dtype).tofile(path)
        views[name] = (path.stat().st_size, path.name)

    def record(operation, start, end, source, output, key=None, *, inputs=0, outputs=64, aux=()):
        weight = bias = source
        taps = 0
        if key is not None:
            role, block = key
            data, _ = layers[key]
            outputs, inputs, taps, width_taps = data.shape
            require(taps == width_taps, 'Noyau non carré')
            weight, bias = f'W_{role}_{block}', f'B_{role}_{block}'
        params = f'params_{len(dispatches)}'
        values = [operation, start, end, inputs, outputs, taps]
        if mlir:
            values.extend((width, height))
        store(params, values, '<u4')
        groups = ((end - start) * width * outputs + 63) // 64
        gx = min(groups, 32768)
        gy = (groups + gx - 1) // gx
        extras = [*aux, *([source] * (3 - len(aux)))]
        dispatches.append((gx, gy, source, weight, bias, output, *extras, params))

    store('X', frame)
    store('reference', reference)
    views['Y'] = (reference.nbytes, '-')
    views['U'] = (height * width * 12 * 4, '-')
    for name in ('S0', 'K1', 'X0', 'X1', 'T1', 'T2', 'C3', 'G', 'CAT'):
        views[name] = (height * width * 64 * 4, '-')
    for (role, block), (weight, bias) in layers.items():
        store(f'W_{role}_{block}', weight)
        store(f'B_{role}_{block}', bias)

    record(4, 0, height, 'X', 'U', outputs=12)
    for stage in plan:
        op = stage['op']
        block = stage['model_block']
        start, end = stage['rows']
        (output,) = stage['writes']
        if op == 'conv_1':
            record(0, start, end, 'U', output, ('stem', None))
        elif op in ('c1_relu', 'c2_relu'):
            record(1, start, end, stage['reads'][0], output, (op[:2], block))
        else:
            record(0, start, end, 'T2', 'C3', ('c3', block))
            gated = 'G' if op == 'c3_gate_cat' else output
            record(2, start, end, 'C3', gated, ('attention', block), aux=(stage['reads'][1],))
            if op == 'c3_gate_cat':
                # La copie sépare la lecture de S0 de son remplacement à la même adresse.
                record(3, start, end, 'S0', 'CAT', ('cat', None), aux=('G', 'K1', 'T1'))
                record(5, start, end, 'CAT', output)
    record(6, 0, height, 'S0', 'Y', ('pixel', None))
    del views['reference']
    lines = [f'span-bands-f32 {width} {height}']
    lines += [f'view {name} {size} {file}' for name, (size, file) in views.items()]
    lines += ['dispatch ' + ' '.join(map(str, row)) for row in dispatches]
    (folder / 'replay.txt').write_text('\n'.join(lines) + '\n')
    receipt = {'model_sha256': model['sha256'], 'shape_rgb': list(reference.shape), 'band': band,
               'shape_internal': [height, width], 'native_body_dispatches': len(plan),
               'vulkan_dispatches': len(dispatches), 'source_capture': capture_proof,
               'parameter_words': 8 if mlir else 6,
               'oracle_sha256': digest(folder / 'reference.raw'),
               'files': {path.name: digest(path) for path in folder.iterdir()}}
    (folder / 'fixture.json').write_text(json.dumps(receipt, indent=2) + '\n')


def compare(folder, output):
    receipt = json.loads((folder / 'fixture.json').read_text())
    require(all(digest(folder / name) == expected for name, expected in receipt['files'].items()),
            'Identité des données du rejeu')
    reference = np.fromfile(folder / 'reference.raw', FLOAT32)
    candidate = np.fromfile(output, FLOAT32)
    require(candidate.shape == reference.shape and np.isfinite(candidate).all(), 'Sortie invalide')
    diff = np.abs(candidate - reference)
    stats = {'values': len(candidate), 'max_abs': float(diff.max()), 'p99_abs': float(np.quantile(diff, .99)),
             'output_sha256': digest(output)}
    print(json.dumps(stats))
    require(stats['max_abs'] <= 5e-5, 'Écart maximum du rejeu supérieur à 5e-5')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--compare', type=Path)
    cli.add_argument('--band', type=int)
    cli.add_argument('--deployment-shape', action='store_true')
    cli.add_argument('--capture', type=Path, nargs=2, metavar=('RECIPE', 'TRACE'))
    cli.add_argument('--mlir', action='store_true', help='Ajoute les dimensions à l’interface des tampons MLIR')
    args = cli.parse_args()
    if args.capture and (not args.deployment_shape or args.compare):
        cli.error('--capture demande --deployment-shape en préparation')
    if args.compare:
        compare(args.folder, args.compare)
    elif args.deployment_shape:
        prepare(args.folder, height=540, width=960, band=args.band or 128, capture=args.capture, mlir=args.mlir)
    else:
        prepare(args.folder, band=args.band or 28, mlir=args.mlir)


if __name__ == '__main__':
    main()
