#!/usr/bin/env python3
"""Réemploi des traits RIFE sur une même paire à ×8, ou de B dans la paire suivante.

Avec le binaire span_layer (measure-fragment), chronomètre la passe de mouvement
avec les traits de la paire précédente déjà résidents. --suite ne recalcule que la
nouvelle image C du couple (B,C). La création des traits de (A,B) est mesurée à part.

Avec --sequence, fournir le binaire sequence_rife de ce dossier. Le témoin dense
et le candidat partent à froid et rendent flot et masque aux sept instants successifs
de chacune des deux paires. Le candidat obtient les traits comme troisième sortie de
la passe initiale. Les transferts de contrôle des 14 sorties suivent les séries ABBA.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from couche_span import cuda_environment, digest, records
from plans_cudnn import convolution_plans
from serie import essai_exclusif

H, W = 768, 1280
PAIR = [1, 11, H, W]
FEATURES = [2, 4, H, W]
WIDTHS = [[96, 64, 32, 16], [96, 64, 48, 32, 16]]


def manifests(source, follows):
    raw = source.read_bytes()
    if raw[:8] != b'KZMLIR01':
        raise ValueError('manifeste SDK requis')
    length = int.from_bytes(raw[8:16], 'little')
    graph = json.loads(raw[16:16 + length])
    blob = bytearray(raw[16 + length:])
    tensors, nodes = list(graph['tensors']), graph['nodes']
    [pair] = graph['inputs']
    flow, mask = graph['outputs']

    def fp16(index, dims):
        return tensors[index]['dtype'] == 'f16' and tensors[index]['dims'] == dims

    if (graph['family'] != 'motion' or graph['io'] != 'f16' or not fp16(pair, PAIR)
            or not fp16(flow, [1, 4, H, W]) or not fp16(mask, [1, 1, H, W])):
        raise ValueError('RIFE mouvement FP16 1280×768 avec flot et masque requis')
    split, reshape, enc = nodes[:3]
    kernels = [tensors[n['ins'][1]]['dims'] for n in nodes if n['op'] == 'KirariIFBlock']
    if (not any(kernels == [[c, 28 if j else 15, 3, 3] for j, c in enumerate(net)] for net in WIDTHS)
            or [n for n in nodes if n['op'] == 'KirariEncoder'] != [enc]
            or split['op'] != 'Split' or split['ins'][0] != pair or len(split['outs']) != 4
            or reshape['op'] != 'Reshape' or reshape['ins'][0] != split['outs'][0]
            or enc['ins'][0] != reshape['outs'][0] or len(enc['ins']) != 9):
        raise ValueError('chaîne RVB vers l’encodeur du 4.22 lite ou 4.25 dense requise')
    [features] = enc['outs']
    if not (fp16(split['outs'][0], [1, 6, H, W]) and fp16(reshape['outs'][0], [2, 3, H, W])
            and fp16(features, FEATURES)):
        raise ValueError('forme du lot encodeur imprévue')
    split_source = blob[split['offset']:split['offset'] + split['size']].decode()
    rgb = (r'%v0 = "stablehlo.slice"\(%arg0\) \{start_indices = array<i64: 0, 0, 0, 0>, '
           r'limit_indices = array<i64: 1, 6, 768, 1280>, strides = array<i64: 1, 1, 1, 1>\}')
    if not re.search(rgb, split_source):
        raise ValueError('la tranche RVB de l’entrée du lecteur a changé')

    def allocation(dims):
        index = len(tensors)
        tensors.append({'dims': dims, 'dtype': 'f16'})
        return index

    def side(x, start):
        dims = tensors[x]['dims']
        y = allocation([1, *dims[1:]])
        src, dst = ('tensor<' + 'x'.join(map(str, ds)) + 'xf16>' for ds in [dims, tensors[y]['dims']])
        mlir = (f'module {{func.func @main(%x: {src}) -> {dst} {{\n'
                f' %y = stablehlo.slice %x [{start}:{start+1}, 0:{dims[1]}, 0:{H}, 0:{W}] : ({src}) -> {dst}\n'
                f' return %y : {dst}\n}}}}').encode()
        at = len(blob)
        blob.extend(mlir)
        return {'op': 'Slice', 'name': 'rife/une_image', 'ins': [x], 'outs': [y], 'offset': at, 'size': len(mlir)}

    previous = allocation(PAIR)
    cached = allocation(FEATURES)
    out = allocation([1, 5, H, W])
    join = {'op': 'Concat', 'name': 'rife/flot_et_masque_banc', 'ins': [flow, mask], 'outs': [out], 'i': [1]}

    def variant(ins, ops, outs):
        return {**graph, 'tensors': tensors, 'inputs': ins, 'outputs': outs, 'nodes': ops}

    common = [pair, previous, cached]
    direct = variant(common, nodes + [join], [out])
    encode = variant([pair, previous], [{**split, 'ins': [previous, *split['ins'][1:]]}, reshape, enc], [features])
    if follows:
        old_b = side(cached, 1)
        new_b = side(reshape['outs'][0], 1)
        fresh = allocation([1, 4, H, W])
        once = {**enc, 'ins': [new_b['outs'][0], *enc['ins'][1:]], 'outs': [fresh]}
        assembled = {'op': 'Concat', 'name': 'rife/traits_B_C', 'ins': [old_b['outs'][0], fresh],
                     'outs': [features], 'i': [0]}
        tail = [split, reshape, old_b, new_b, once, assembled, *nodes[3:], join]
    else:
        # Même A et même B. Seul u change dans le tenseur de la passe courante.
        tail = [{**n, 'ins': [cached if x == features else x for x in n['ins']]} for n in nodes if n is not enc] + [join]
    return {'direct': direct, 'encodage': encode, 'reprise': variant(common, tail, [out])}, blob


def prepare_pairs(args, out):
    base = np.fromfile(args.grille, dtype='<f2').reshape(PAIR)
    rgb = [np.fromfile(p, dtype='<f2').reshape(1, 7, H, W)[:, :6] for p in args.paires]
    if not np.array_equal(rgb[0][:, 3:], rgb[1][:, :3]) or np.array_equal(rgb[0][:, 3:], rgb[1][:, 3:]):
        raise ValueError('deux paires adjacentes aux RGB identiques pour B, et une image C nouvelle, sont requises')
    paths = []
    pairs = [('actuelle', rgb[1 if args.suite else 0], 3 / 8), ('précédente', rgb[0], 1 / 8)]
    for name, pixels, u in pairs:
        data = base.copy()
        data[:, :6] = pixels
        data[:, 6] = u
        target = out / (name + '.fp16')
        data.tofile(target)
        paths.append(target)
    return paths


def score_outputs(out):
    direct, reuse = [
        np.fromfile(out / (name + '.fp16'), dtype='<f2').reshape(5, H, W)
        for name in ('direct', 'reprise')
    ]
    scores = {}
    for name, channels in [('flot', slice(0, 4)), ('masque', slice(4, 5))]:
        a, b = direct[channels], reuse[channels]
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('sorties non finies')
        delta = a.astype('f4') - b.astype('f4')
        scores[name] = {
            'mots_différents': int(np.count_nonzero(a.view('u2') != b.view('u2'))),
            'max_abs': float(np.abs(delta).max()),
            'rms': float(np.sqrt(np.mean(delta**2))),
        }
    return scores


def common_plans(out):
    plans = []
    for name in ('direct', 'reprise', 'encodage'):
        cache, = out.glob(name + '.mlir*.pjrt')
        plans.append(Counter(convolution_plans(cache).values()))
    direct, reuse, encoder = plans
    return {
        'direct': direct.total(), 'reprise': reuse.total(), 'encodeur': encoder.total(),
        'direct_reprise_communes': (direct & reuse).total(),
        'direct_reprise_plus_encodeur_communes': (direct & (reuse + encoder)).total(),
    }


def write_modules(frontend, out, variants, blob):
    for name, graph in variants.items():
        descriptor = json.dumps(graph, separators=(',', ':')).encode()
        manifest = out / (name + '.kzir')
        manifest.write_bytes(b'KZMLIR01' + len(descriptor).to_bytes(8, 'little') + descriptor + blob)
        mlir = out / (name + '.mlir')
        subprocess.run([frontend, manifest, mlir], check=True)
        if 'stablehlo.custom_call' in mlir.read_text():
            raise ValueError(f'{name} contient un appel externe')


def sequence(args):
    # La paire initiale rend le flot, le masque et les traits du lot dans le même appel PJRT.
    # Aux instants suivants le lot reste chez le client. À la transition, B passe dans la case A.
    same, same_blob = manifests(args.manifeste, False)
    following, following_blob = manifests(args.manifeste, True)
    direct, reuse, follows = same['direct'], same['reprise'], following['reprise']
    [pair, _, cached] = direct['inputs']
    [features] = same['encodage']['outputs']
    [flow, mask] = direct['nodes'][-1]['ins']

    def external(graph, inputs, outputs):
        return {**graph, 'inputs': inputs, 'outputs': outputs, 'nodes': graph['nodes'][:-1]}

    out = args.sortie
    out.mkdir(parents=True, exist_ok=False)
    write_modules(args.frontal, out, {
        'direct': external(direct, [pair], [flow, mask]),
        'froid': external(direct, [pair], [flow, mask, features]),
        'instants': external(reuse, [pair, cached], [flow, mask]),
    }, same_blob)
    # Une transition peut aussi recalculer les deux RGB sans réutiliser l'ancien B.
    # Les deux expériences conservent les mêmes arguments et les trois sorties PJRT.
    new_pair, payload = (direct, same_blob) if args.reencoder_paire else (follows, following_blob)
    write_modules(args.frontal, out, {'suite': external(new_pair, [pair, cached], [flow, mask, features])}, payload)
    paths = prepare_pairs(args, out)
    with (out / 'mesures.tsv').open('w') as stream:
        subprocess.run([args.banc, args.plugin, str(args.passes)], cwd=out, env=cuda_environment(args.plugin),
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    stats = (out / 'mesures.tsv').read_text()
    report = {
        'sha256_manifeste': digest(args.manifeste), 'sha256_banc': digest(args.banc),
        'sha256_paires': {p.name: digest(p) for p in paths}, 'instants_par_paire': 7,
        'nouvelle_paire': 'deux RGB' if args.reencoder_paire else 'nouveau B seul',
        'rounds': [], 'sorties': [],
    }
    for i, method in enumerate(['direct', 'reprise', 'reprise', 'direct']):
        rows = [float(l.split('\t')[3]) / 1e6 for l in stats.splitlines() if l.startswith(f'sequence_ns\t{i}\t')]
        if len(rows) != args.passes:
            raise ValueError(f'série incomplète pour {method}, passage {i}')
        report['rounds'].append({'variant': method, 'round': i, 'samples': len(rows),
                                'median_ms_14_passes': float(np.median(rows)), 'p95_ms_14_passes': float(np.percentile(rows, 95))})
    for i, series in enumerate(report['rounds']):
        steps = [l.split('\t') for l in stats.splitlines() if l.startswith(f'step_ns\t{i}\t')]
        if steps:
            if len(steps) != 14 * args.passes:
                raise ValueError(f'chronométrage incomplet des étapes, passage {i}')
            for group, indexes in [('première', [0]), ('suivante', [7]), ('même_paire', [*range(1, 7), *range(8, 14)])]:
                durations = [int(s[4]) / 1e6 for s in steps if int(s[3]) in indexes]
                series[group + '_médiane_ms'] = float(np.median(durations))
    for k in range(14):
        result = {'paire': k // 7 + 1, 'instant': (1 + k % 7) / 8}
        for index, (name, channels) in enumerate([('flot', 4), ('masque', 1)]):
            a, b = [np.fromfile(out / f'{mode}-{k}-{index}.fp16', dtype='<f2').reshape(channels, H, W)
                    for mode in ['direct', 'reprise']]
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError('sorties non finies')
            result[name] = {'mots_différents': int(np.count_nonzero(a.view('u2') != b.view('u2'))),
                            'max_abs': float(np.abs(a.astype('f4') - b.astype('f4')).max())}
        report['sorties'].append(result)
    plans = {n: Counter(convolution_plans(out / (n + '.pjrt')).values()) for n in ('direct', 'froid', 'instants', 'suite')}
    report['plans_cuDNN'] = {name: {'nombre': p.total(), 'communs_avec_direct': (plans['direct'] & p).total()}
                             for name, p in plans.items()}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (out / 'rapport.json').write_text(text + '\n')
    print(text)


def run(args):
    variants, blob = manifests(args.manifeste, args.suite)
    out = args.sortie
    out.mkdir(parents=True, exist_ok=False)
    write_modules(args.frontal, out, variants, blob)
    paths = prepare_pairs(args, out)
    case = {
        'variants': ['direct', 'reprise'], 'resident_program': 'encodage.mlir', 'output': [1, 5, H, W],
        'inputs': [{'shape': PAIR, 'file': p.name} for p in paths] + [{'shape': FEATURES}],
    }
    (out / 'case.json').write_text(json.dumps(case))
    with (out / 'mesures.tsv').open('w') as stream:
        subprocess.run([args.banc, 'measure-fragment', args.plugin, out, str(args.passes), str(args.chauffe)],
                       env=cuda_environment(args.plugin), stdout=stream, stderr=subprocess.STDOUT, check=True)
    stats = (out / 'mesures.tsv').read_text()
    report = {
        'suite': args.suite, 'sha256_manifeste': digest(args.manifeste), 'sha256_banc': digest(args.banc),
        'sha256_paires': {p.name: digest(p) for p in paths}, 'memory_bytes': {}, 'rounds': [],
    }
    records(args, stats, report, case['variants'])
    timing = [int(line.split('\t')[2]) / 1e6 for line in stats.splitlines() if line.startswith('resident_input_ns\t')]
    if len(timing) != args.passes:
        raise ValueError('chronométrage incomplet de l’encodeur')
    report['encodeur_des_deux_images_ms'] = float(np.median(timing))
    report.update(score_outputs(out))
    report['convolutions'] = common_plans(out)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (out / 'rapport.json').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('manifeste', 'frontal', 'banc', 'plugin', 'sortie', 'grille'):
        parser.add_argument('--' + key, type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument('--paires', type=Path, nargs=2, required=True, help='deux paires RVB/u capturées [1,7,768,1280]')
    parser.add_argument('--reencoder-paire', action='store_true', help='avec --sequence, recalculer le lot complet au passage (A,B) vers (B,C)')
    parser.add_argument('--sequence', action='store_true', help='quatorze sorties via le binaire sequence_rife, sept instants par paire')
    parser.add_argument('--suite', action='store_true', help='paire suivante avec réemploi de B')
    parser.add_argument('--passes', type=int, default=80)
    parser.add_argument('--chauffe', type=int, default=10)
    args = parser.parse_args()
    if args.reencoder_paire and not args.sequence:
        parser.error('--reencoder-paire requiert --sequence')
    if args.passes < 2 or args.chauffe < 1:
        parser.error('au moins deux passes et une chauffe')
    with essai_exclusif():
        if args.sequence:
            args.suite = True
            sequence(args)
        else:
            run(args)
