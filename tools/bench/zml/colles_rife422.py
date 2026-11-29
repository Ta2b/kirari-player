#!/usr/bin/env python3
"""Compare la table RGB + traits du vrai RIFE 4.22 lite en 1920 × 1088 avec son rangement FP16 sur 128 bits.

Les deux sorties du réseau complet conservent leur ABI. Le traceur Zig encode une fois la table commune
aux blocs D4, D2 et D1. Leurs trois fenêtres sont décodées après le Gather, avant leur interpolation FP32.
Copier colles_rife422/{BUILD.bazel,main.zig} et src/gpu/zml/sdk/trace.zig dans un paquet du SDK puis
construire la cible :colles. Le runner span_layer en mode 0/0 compile sans exécuter ce réseau à deux sorties.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

from couche_span import cuda_environment, digest
from d2_rife import read_case
from serie import essai_exclusif
from warp_final_rife import one, op_locations

HEIGHT = 1088
WIDTH = 1920
TABLE = 'tensor<2x1088x1920x2xui64>'
RAW = 'tensor<2x7x1088x1920xf16>'
FLOAT = RAW.replace('xf16>', 'xf32>')
EIGHT = 'tensor<2x1088x1920x8xf16>'
SSA = r'(%\w+)'


def check(ok, text):
    if not ok:
        raise ValueError(text)


def linked_source(source):
    ir, _ = read_case(Path(str(source) + '.kzir'))
    tensors = ir['tensors']
    blocks = [n for n in ir['nodes'] if n['op'] == 'KirariIFBlock']
    warps = [n for n in ir['nodes'] if n['op'] == 'GridSample']
    check(ir['family'] == 'motion' and ir['io'] == 'f16' and len(ir['inputs']) == 1
          and tensors[ir['inputs'][0]]['dims'] == [1, 11, HEIGHT, WIDTH]
          and [tensors[n['ins'][1]]['dims'][0] for n in blocks] == [96, 64, 32, 16]
          and [tensors[i]['dims'] for i in ir['outputs']] == [[1, c, HEIGHT, WIDTH] for c in (4, 1)],
          'module mouvement complet 4.22 lite FP16 au format 1920 × 1088 requis')
    check([n['name'] for n in warps] == ['/GridSample', '/GridSample_1', '/GridSample_2']
          and len({n['ins'][0] for n in warps}) == 1, 'les trois warps doivent partager la même image')

    lines = source.read_text().splitlines()
    cast = re.compile(r'^    ' + SSA + ' = stablehlo.convert ' + SSA + r' : \(' + RAW + r'\) -> ' + FLOAT + r' (loc\(#loc\d+\))$')
    pos, (table, raw, loc) = one(((i, m.groups()) for i, line in enumerate(lines) if (m := cast.fullmatch(line))),
                                 'table FP16 commune portée en FP32')
    join = one((line for line in lines[:pos] if line.lstrip().startswith(raw + ' = ')), 'table RGB et traits')
    check('stablehlo.concatenate' in join and 'dim = 1 : (tensor<2x3x1088x1920xf16>, tensor<2x4x1088x1920xf16>)' in join,
          'la concaténation doit ranger les trois couleurs puis les quatre traits issus de la même image')
    users = [i for i in range(pos + 1, len(lines)) if re.search(re.escape(table) + r'\b', lines[i])]
    check(len(users) == 3, 'réemploi exact aux trois échelles requis')
    return lines, pos, raw, loc, table, users


def windows(lines, users, table, source, source_type):
    for i, label, factor in zip(users, ('/block1/Resize', '/GridSample_1', '/GridSample_2'), (2, 1, 1), strict=True):
        line = lines[i]
        h, w = HEIGHT // factor, WIDTH // factor
        index = f'tensor<2x{h}x{w}x2xi32>'
        dest = f'tensor<2x{h}x{w}x7x2x2xf32>'
        match = re.match('    ' + SSA + r' = "stablehlo.gather"\(' + re.escape(table) + ', ' + SSA + r'\) ', line)
        layout = ('offset_dims = [3, 4, 5], operand_batching_dims = [0], start_indices_batching_dims = [0], '
                  'start_index_map = [2, 3], index_vector_dim = 3')
        locations = op_locations(lines, label)
        check(match and layout in line and 'indices_are_sorted = false, slice_sizes = array<i64: 1, 7, 2, 2>' in line
              and f'({FLOAT}, {index}) -> {dest}' in line and line.endswith(locations), 'fenêtre inattendue à ' + label)
        name = 'fenetreD4' if factor == 2 else 'fenetreD1D2'
        loc = line.rsplit(' ', 1)[-1]
        yield i, f'    {match[1]} = func.call @{name}({source}, {match[2]}) : ({source_type}, {index}) -> {dest} {loc}'


def private(path):
    function = one(re.findall(r'^  func.func @main\(.*?^  }', path.read_text(), re.S | re.M), path.stem)
    function = re.sub(r' loc\(#loc\d*\)', '', function)
    return function.replace('func.func @main(', 'func.func private @' + path.stem + '(', 1)


def prepare(args):
    source, out = args.source, args.sortie
    lines, pos, raw, loc, table, users = linked_source(source)
    packed = not args.fp16
    table_type = RAW if args.fp16 else EIGHT if args.hwc8 else TABLE
    changes = list(windows(lines, users, table, '%table8' if packed else raw, table_type))
    out.mkdir(parents=True, exist_ok=False)
    layout = 'seven' if args.fp16 else 'eight' if args.hwc8 else 'words'
    subprocess.run([args.emetteur.resolve(), out.resolve(), layout], check=True)
    (out / 'direct.mlir').write_bytes(source.read_bytes())
    lines[pos] = f'    %table8 = func.call @pixels8({raw}) : ({RAW}) -> {table_type} {loc}' if packed else ''
    for i, call in changes:
        lines[i] = call
    end = one((i for i, line in enumerate(lines) if line.startswith('  } loc(')), 'fin de la fonction principale')
    names = ['fenetreD4', 'fenetreD1D2']
    if packed:
        names.insert(0, 'pixels8')
    functions = [private(out / (name + '.mlir')) for name in names]
    lines[end+1:end+1] = functions
    candidate = out / 'pixels.mlir'
    candidate.write_text('\n'.join(lines) + '\n')
    case = {'variants': ['direct', 'pixels'], 'inputs': [{'shape': [1, 11, HEIGHT, WIDTH], 'file': 'inutilise.fp16'}],
            'output': [1, 4, HEIGHT, WIDTH]}
    (out / 'case.json').write_text(json.dumps(case) + '\n')
    files = [source, Path(str(source) + '.kzir'), candidate, args.emetteur]
    if args.plugin:
        files += [args.banc, args.plugin]
    provenance = {str(f): digest(f) for f in files}
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'emetteur', 'sortie'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--banc', type=Path)
    parser.add_argument('--plugin', type=Path)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument('--fp16', action='store_true', help='garder sept valeurs FP16 et élargir après le Gather')
    layout.add_argument('--hwc8', action='store_true', help='ranger huit valeurs FP16 par pixel sans bitcast')
    args = parser.parse_args()
    if bool(args.banc) != bool(args.plugin):
        parser.error('indiquer --banc et --plugin ensemble')
    with essai_exclusif():
        prepare(args)
        if args.banc:
            with (args.sortie / 'compilation.log').open('w') as log:
                subprocess.run([args.banc, 'measure-fragment', args.plugin, args.sortie, '0', '0'],
                               env=cuda_environment(args.plugin), stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
