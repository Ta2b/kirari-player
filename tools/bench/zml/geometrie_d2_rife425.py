#!/usr/bin/env python3
"""Mesure le pack D2 du RIFE 4.25 dense, avant sa première convolution 28→32.

Le témoin reprend le préfixe du SDK. Le candidat encode par pixel les deux indices,
les deux fractions Q20 et la validité dans un mot de 64 bits. Le gather garde sa
fenêtre 2×2 des sept canaux et l'interpolation conserve ses opérations FP32.

Le frontal Zig du lecteur utilise cette variante quand sa cible //kirari:span_frontend
est construite avec --define=kirari_zml_rife425_d2_pied64=true. Sans cette option,
la même cible conserve le warp dense.
"""
import argparse
import json
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess
import tempfile

import numpy as np

from bandes_warp_rife425 import HEIGHT, WIDTH, SSA, shape, spatial_buffers, tensor
from couche_span import cuda_environment, digest, records
from pjrt_hlo import extract, fields, varint
from plans_cudnn import convolution_plans
from serie import essai_exclusif
from warp_final_rife import SHAPE, input_pair, one, op_locations, sizes

GRID = [2, HEIGHT, WIDTH]
OUTPUT = [1, HEIGHT // 2, WIDTH // 2, 28]
VARIANTS = ['direct', 'pied64']


def prefix(module, full=False):
    lines = module.read_text().splitlines()
    entry = one((i for i, line in enumerate(lines) if 'func.func @main(' in line), '@main')
    if tensor(SHAPE, 'f16') not in lines[entry]:
        raise ValueError('entrée RIFE 11×768×1280 FP16 requise')
    # Les cinq blocs, dont le dernier à pleine résolution, distinguent le 4.25 dense.
    locs = op_locations(lines, '/block4/conv0/conv0.0/conv0.0.0/Conv')
    last = one((l for l in lines if 'stablehlo.convolution(' in l and l.endswith(locs)), 'bloc D1')
    locs = op_locations(lines, '/block3/conv0/conv0.0/conv0.0.0/Conv')
    conv = one((l for l in lines if 'stablehlo.convolution(' in l and l.endswith(locs)), 'bloc D2')
    if ('tensor<16x28x3x3xf16>' not in last or 'tensor<32x28x3x3xf16>' not in conv
            or 'stride = [2, 2]' not in conv):
        raise ValueError('poids ou forme de la convolution inattendus')
    x = SSA.findall(conv.partition('stablehlo.convolution(')[2])[0]
    end = one((i for i, l in enumerate(lines) if l.strip().startswith(x + ' = ')), x)
    nchw, output = tensor([1, 28, *OUTPUT[1:3]], 'f16'), tensor(OUTPUT, 'f16')
    if not lines[end].endswith(op_locations(lines, '/block3/Resize')) or nchw not in lines[end]:
        raise ValueError('redimensionnement D2 attendu devant la convolution')
    tail = one((i for i, l in enumerate(lines) if l.lstrip().startswith('return ')), 'sortie')
    if full:
        # Le banc résident rend un seul tampon. Réunir le flot et le masque après le réseau,
        # de la même façon pour les deux variantes, sans recalculer le warp final du lecteur.
        motion = tensor([1, 4, HEIGHT, WIDTH], 'f16')
        mask = tensor([1, 1, HEIGHT, WIDTH], 'f16')
        packed_output = tensor([1, 5, HEIGHT, WIDTH], 'f16')
        if f': {motion}, {mask} loc(' not in lines[tail]:
            raise ValueError('sorties du mouvement 4.25 distribuées inattendues')
        flows, alpha = SSA.findall(lines[tail])
        lines[entry] = lines[entry].split(' -> ')[0] + ' -> ' + packed_output + ' {'
        return [*lines[:tail], f'    %motion_out = stablehlo.concatenate {flows}, {alpha}, dim = 1 : '
                f'({motion}, {mask}) -> {packed_output}', f'    return %motion_out : {packed_output}', *lines[tail+1:]]
    lines[entry] = lines[entry].split(' -> ')[0] + ' -> ' + output + ' {'
    return [*lines[:end + 1], f'    %d2_pack = stablehlo.transpose {x}, dims = [0, 2, 3, 1] : ({nchw}) -> {output}',
            f'    return %d2_pack : {output}', *lines[tail + 1:]]


def geometry(axes, weights, finite):
    f, i, w, mask = (tensor(GRID, t) for t in ('f32', 'i32', 'i64', 'i1'))
    cols = tensor([*GRID, 1], 'i32')
    result = []

    def add(name, expression):
        result.append(f'    %g_{name} = stablehlo.{expression}')

    def cast(name, source, before, after):
        add(name, f'convert {source} : ({before}) -> {after}')

    def word(axis, idx, terms, shift, idx_shift, idx_bits):
        add(f'{axis}_frac', 'subtract ' + ', '.join(terms) + f' : {f}')
        add(f'{axis}_q', f'multiply %g_{axis}_frac, %g_scale : {f}')
        add(f'{axis}_round', f'round_nearest_even %g_{axis}_q : {f}')
        cast(f'{axis}_int', f'%g_{axis}_round', f, w)
        cast(f'{axis}_index', idx, i, w)
        add(f'{axis}_offset', f'constant dense<{idx_shift}> : {w}')
        add(f'{axis}_shift', f'constant dense<{shift}> : {w}')
        add(f'{axis}_mask', f'constant dense<{(1 << idx_bits)-1}> : {w}')
        add(f'{axis}_field', f'shift_left %g_{axis}_int, %g_{axis}_shift : {w}')
        add(f'{axis}_pos', f'shift_left %g_{axis}_index, %g_{axis}_offset : {w}')
        add(f'{axis}_part', f'or %g_{axis}_field, %g_{axis}_pos : {w}')

    # 11 bits pour x, 10 pour y, 21 par fraction (dont la valeur 1 exacte), un bit de validité.
    # Une fraction diffère d'au plus 2⁻²¹. Au-delà du huitième pixel, les fractions FP32
    # sont déjà des multiples de 2⁻²⁰ et leur reconstruction est exacte.
    add('scale', f'constant dense<1.048576E+6> : {f}')
    add('recip', f'constant dense<9.5367431640625E-7> : {f}')
    add('frac_mask', f'constant dense<2097151> : {w}')
    add('high', f'constant dense<63> : {w}')
    for component, ssa in enumerate(finite):
        add(f'finite{component}', f'is_finite {ssa} : ({f}) -> {mask}')
    add('valid', f'and %g_finite0, %g_finite1 : {mask}')
    cast('flag', '%g_valid', mask, w)
    add('flagbit', f'shift_left %g_flag, %g_high : {w}')
    word('x', axes[1], weights[0], 21, 0, 11)
    word('y', axes[0], weights[1], 42, 11, 10)
    add('xy', f'or %g_x_part, %g_y_part : {w}')
    # Une coordonnée non finie ne doit jamais pouvoir produire un indice hors domaine.
    add('zero', f'constant dense<0> : {w}')
    add('safe', f'select %g_valid, %g_xy, %g_zero : {mask}, {w}')
    add('word', f'or %g_safe, %g_flagbit : {w}')
    add('shared', f'optimization_barrier %g_word : {w}')
    for axis in ['x', 'y']:
        add(f'{axis}_orig', f'shift_right_logical %g_shared, %g_{axis}_offset : {w}')
        add(f'{axis}_bits', f'and %g_{axis}_orig, %g_{axis}_mask : {w}')
        cast(f'{axis}_idx', f'%g_{axis}_bits', w, i)
        add(f'{axis}_col', f'reshape %g_{axis}_idx : ({i}) -> {cols}')
        add(f'{axis}_extract', f'shift_right_logical %g_shared, %g_{axis}_shift : {w}')
        add(f'{axis}_fixed', f'and %g_{axis}_extract, %g_frac_mask : {w}')
        cast(f'{axis}_asfloat', f'%g_{axis}_fixed', w, f)
        add(f'{axis}_weight', f'multiply %g_{axis}_asfloat, %g_recip : {f}')
    indices = tensor([*GRID, 2], 'i32')
    add('indices', f'concatenate %g_y_col, %g_x_col, dim = 3 : ({cols}, {cols}) -> {indices}')
    add('decoded', f'shift_right_logical %g_shared, %g_high : {w}')
    cast('finite', '%g_decoded', w, mask)
    return result


def packed(lines):
    locs = op_locations(lines, '/GridSample_2')
    ops = {l.strip().partition(' = ')[0]: l.strip().partition(' = ')[2] for l in lines if l.endswith(locs) and ' = ' in l}
    gather, expr = one(((k, v) for k, v in ops.items() if v.startswith('"stablehlo.gather"')), 'gather D2')
    if 'slice_sizes = array<i64: 1, 7, 2, 2>' not in expr or 'start_index_map = [2, 3]' not in expr:
        raise ValueError('fenêtre D2 inattendue')
    _, ids = SSA.findall(expr)
    axes = [one(SSA.findall(ops[k]), 'indice spatial') for k in SSA.findall(ops[ids])]
    weight_ids = [k for k, v in ops.items() if v.startswith('stablehlo.subtract ') and shape(v) == (GRID, 'f32')]
    valid = one((k for k, v in ops.items() if v.startswith('stablehlo.and ') and shape(v) == (GRID, 'i1')), 'validité')
    finite = [one(SSA.findall(ops[k]), 'grille finie') for k in SSA.findall(ops[valid])]
    fractions = [SSA.findall(ops[k]) for k in weight_ids]
    if len(axes) != 2 or len(fractions) != 2 or len(finite) != 2:
        raise ValueError('deux axes et deux fractions FP32 requis')
    for terms, axis in zip(fractions, reversed(axes), strict=True):
        if [terms[1]] != SSA.findall(ops[axis]) or not ops[axis].startswith('stablehlo.convert '):
            raise ValueError('fraction attendue pour la même origine entière')
    before = one((i for i, l in enumerate(lines) if l.strip().startswith(gather + ' = ')), 'position du gather')
    after = lines[before:].copy()
    after[0] = after[0].replace(', ' + ids + ')', ', %g_indices)')
    for old, new in zip([*weight_ids, valid], ['%g_x_weight', '%g_y_weight', '%g_finite'], strict=True):
        source = f'stablehlo.broadcast_in_dim {old}, dims = [0, 2, 3]'
        target = one((i for i, line in enumerate(after) if source in line), old)
        after[target] = after[target].replace(f' {old},', f' {new},')
    return [*lines[:before], *geometry(axes, fractions, finite), *after]


def compare_outputs(directory, shape, full):
    activations = [np.fromfile(directory / (name + '.fp16'), dtype='<f2').reshape(shape) for name in VARIANTS]
    if not all(np.isfinite(v).all() for v in activations):
        raise ValueError('activation D2 non finie')
    x, y = [v.astype(np.float64) for v in activations]
    error = x - y
    signal = np.mean(x * x)
    if not signal:
        raise ValueError('activation D2 nulle')
    axes = (0, 2, 3) if full else (0, 1, 2)
    report = {'relative_l2': float(np.sqrt(np.mean(error * error) / signal)),
              'rmse': float(np.sqrt(np.mean(error * error))), 'max_abs': float(np.max(np.abs(error))),
              'max_abs_par_canal': np.max(np.abs(error), axis=axes).tolist(),
              'mots_différents_par_canal': (activations[0].view('<u2') != activations[1].view('<u2'))
                                            .sum(axis=axes).tolist()}
    if full:
        report['maximum_vecteur_pixels'] = [float(np.hypot(*error[0, i:i+2]).max()) for i in [0, 2]]
        report['amplitude_référence_pixels'] = [dict(zip(('médiane', 'p95', 'max'),
                np.percentile(np.hypot(*x[0, i:i+2]), [50, 95, 100]).tolist(), strict=True)) for i in [0, 2]]
    return report


def d2_kernel(binary):
    module = list(fields(extract(binary)))
    computations = {dict(fields(v))[5]: v for k, v in module if k == 3}
    entry = computations[dict(module)[6]]
    names = []
    for key, raw in fields(entry):
        if key != 2:
            continue
        op = dict(fields(raw))
        if op[2] != b'fusion' or sizes(op[3]) != OUTPUT:
            continue
        callee, _ = varint(op[38], 0)
        fused = [dict(fields(v)) for k, v in fields(computations[callee]) if k == 2]
        if any(v[2] == b'gather' and sizes(v[3]) == [2*HEIGHT*WIDTH, 1, 7, 2, 2] for v in fused):
            names.append(bytes(op[1]).decode().replace('.', '_').replace('-', '_'))
    return one(names, 'noyau GPU fusionné du pack D2')


def traced_rounds(directory, names, samples, warmup):
    db = sqlite3.connect((directory / 'capture.sqlite').as_uri() + '?mode=ro', uri=True)
    kernels = db.execute('''SELECT s.value,(k.end-k.start)*1e-6 FROM CUPTI_ACTIVITY_KIND_KERNEL k
                         JOIN StringIds s ON s.id=k.shortName ORDER BY k.start''').fetchall()
    marks = [i for i, (name, _) in enumerate(kernels) if name in names]
    # Le runner termine par une exécution de chaque programme pour lire les deux sorties.
    # Rejeter toute capture ambiguë, même en présence de noyaux d'autotuning portant le même nom.
    count = 4 * (samples + warmup) + 2
    if len(marks) != count or [kernels[i][0] for i in marks[-2:]] != names:
        raise ValueError(f'capture D2 ambiguë : {len(marks)} lancements au lieu de {count}')
    report = []
    anchors = set()
    for i, variant in enumerate([0, 1, 1, 0]):
        size = samples + warmup
        seq = marks[i*size+warmup:(i+1)*size]
        if any(kernels[j][0] != names[variant] for j in seq):
            raise ValueError('ordre des exécutables différent de la capture ABBA')
        times = [kernels[j][1] for j in seq]
        totals, preparations, signatures = [], [], set()
        for j in seq:
            first = j - 1
            while first >= 0 and not kernels[first][0].startswith('sm80_xmma_'):
                first -= 1
            if first < 0 or j+1 >= len(kernels) or not kernels[j+1][0].startswith('sm80_xmma_'):
                raise ValueError('impossible de borner le segment D2 par deux convolutions sur cette carte')
            anchors.add((kernels[first][0], kernels[j+1][0]))
            segment = kernels[first+1:j+1]
            signatures.add(tuple(name for name, _ in segment))
            totals.append(sum(ms for _, ms in segment))
            preparations.append(sum(ms for _, ms in segment[:-1]))
        if len(signatures) != 1 or len(anchors) != 1:
            raise ValueError('segment D2 différent entre les passes ou convolutions adjacentes non identiques')
        report.append({'variante': VARIANTS[variant], 'noyau': names[variant], 'mesures': len(times),
                       'mediane_ms': statistics.median(times), 'p95_ms': float(np.percentile(times, 95)),
                       'segment': list(next(iter(signatures))), 'bornes': list(next(iter(anchors))),
                       'préparation_mediane_ms': statistics.median(preparations),
                       'segment_complet_mediane_ms': statistics.median(totals)})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ['module', 'sortie', 'banc', 'plugin']:
        parser.add_argument('--' + arg, type=lambda s: Path(s).resolve(), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--entree', type=lambda s: Path(s).resolve())
    source.add_argument('--video', type=lambda s: Path(s).resolve(), help='deux images consécutives du média')
    parser.add_argument('--instant', type=float, default=2.0)
    parser.add_argument('--passes', type=int, default=100)
    parser.add_argument('--chauffe', type=int, default=15)
    parser.add_argument('--entier', action='store_true', help='mesurer les cinq blocs et les deux sorties')
    parser.add_argument('--trace', action='store_true', help='isoler le temps CUDA du noyau D2 sous Nsight')
    args = parser.parse_args()
    if args.passes < 2 or args.chauffe < 1:
        parser.error('au moins deux mesures et un préchauffage')
    direct = prefix(args.module, args.entier)
    programs = [direct, packed(direct)]
    directory = args.sortie
    directory.mkdir(parents=True, exist_ok=False)
    modules = [directory / (name + '.mlir') for name in VARIANTS]
    for path, program in zip(modules, programs, strict=True):
        path.write_text('\n'.join(program) + '\n')
    input_pair(args, directory / 'entree.fp16')
    output = [1, 5, HEIGHT, WIDTH] if args.entier else OUTPUT
    case = {'variants': VARIANTS, 'inputs': [{'shape': SHAPE, 'file': 'entree.fp16'}], 'output': output}
    (directory / 'case.json').write_text(json.dumps(case) + '\n')
    env = cuda_environment(args.plugin)
    log = directory / 'pjrt.tsv'
    command = [args.banc, 'measure-fragment', args.plugin, directory, str(args.passes), str(args.chauffe)]
    if args.trace:
        command = ['nsys', 'profile', '--sample=none', '--cpuctxsw=none', '--trace=cuda',
                   '--cuda-graph-trace=node', '--stats=false', '-o', directory / 'capture', *command]
    with tempfile.TemporaryDirectory(dir=directory, prefix='tmp-') as scratch, log.open('w') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env={**env, 'TMPDIR': scratch}, check=True)
    report = {'case': case, 'rounds': [], 'memory_bytes': {}, 'XLA_FLAGS': env.get('XLA_FLAGS'),
              'instant_vidéo': args.instant if args.video else None,
              'sha256': {str(p): digest(p) for p in [args.module, args.entree or args.video, directory/'entree.fp16',
                                                       args.plugin, args.banc, *modules]}}
    records(args, log.read_text(), report, VARIANTS)
    plans, names = [], []
    for name in VARIANTS:
        binary = one(directory.glob(name + '.mlir.*.0.pjrt'), name)
        (directory / (name + '.hlo.pb')).write_bytes(extract(binary))
        plans.append(convolution_plans(binary))
        names.append(d2_kernel(binary))
        report[name + '_buffers'] = spatial_buffers(binary, WIDTH)
    report['plans_amont'] = {'total': len(plans[0]), 'total_candidat': len(plans[1]),
                             'identiques': sum(plan == plans[1].get(key) for key, plan in plans[0].items())}
    report['qualité'] = compare_outputs(directory, output, args.entier)
    if args.trace:
        with (directory / 'export-trace.log').open('w') as stream:
            subprocess.run(['nsys', 'export', '--type=sqlite', '-o', directory / 'capture.sqlite',
                            directory / 'capture.nsys-rep'], stdout=stream, stderr=subprocess.STDOUT, check=True)
        report['temps_noyau_D2'] = traced_rounds(directory, names, args.passes, args.chauffe)
    (directory / 'rapport.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(directory / 'rapport.json')


if __name__ == '__main__':
    with essai_exclusif():
        main()
