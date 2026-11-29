#!/usr/bin/env python3
"""Mesure le D4 compact dans le graphe complet du RIFE 4.25 lite FP16 à 720p.

Construire :compact depuis le SDK ZML épinglé, en y copiant d4_rife425_lite/ avec
trace.zig, motion_sampling.zig et rife_warp_d2.zig du frontal. Le témoin est le module du
lecteur et conserve ses poids. Le banc résident rassemble les cinq canaux dans un seul
tampon ; direct-lecteur.mlir et compact-lecteur.mlir gardent les deux sorties.
"""
import argparse
from pathlib import Path
import json
import re
import shutil
import subprocess
import tempfile

import numpy as np

from colles_rife422 import private
from colles_rife422_audit import arguments
from couche_span import cuda_environment, digest, records
from d2_rife import read_case
from pjrt_hlo import executable_fields, fields
from plans_cudnn import convolution_plans
from serie import essai_exclusif
from warp_final_rife import one, op_locations

H, W = 768, 1280
SSA = re.compile(r'%\w+')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_graph(module):
    g, _ = read_case(Path(str(module) + '.kzir'))
    t = g['tensors']
    nodes = g['nodes']
    producers = {i: n for n in nodes for i in n['outs']}
    def parent(n, index, opcode):
        p = producers[n['ins'][index]]
        require(p['op'] == opcode, f"{opcode} attendu avant {n['name']}")
        return p
    blocks = [n for n in nodes if n['op'] == 'KirariIFBlock']
    require(g['family'] == 'motion' and g['io'] == 'f16' and len(blocks) == 5
            and [t[x]['dims'] for x in g['inputs']] == [[1, 11, H, W]]
            and [t[x]['dims'] for x in g['outputs']] == [[1, c, H, W] for c in (4, 1)],
            'ABI du lecteur RIFE 4.25 lite FP16 à 720p requise')
    require([t[n['ins'][1]]['dims'][0] for n in blocks] == [96, 64, 48, 32, 12]
            and [t[n['ins'][0]]['dims'][2:] for n in blocks] == [[H//d, W//d] for d in (32, 16, 8, 4, 1)]
            and t[blocks[3]['ins'][1]]['dims'] == [32, 28, 3, 3], 'largeurs ou échelles IFBlock différentes')
    cast = parent(blocks[3], 0, 'Cast')
    down = parent(cast, 0, 'Resize')
    join = parent(parent(down, 0, 'Cast'), 0, 'Concat')
    flatten = parent(join, 0, 'Reshape')
    warp = parent(parent(flatten, 0, 'Cast'), 0, 'GridSample')
    require(join['i'] == [1] and [t[i]['dims'] for i in join['ins']] == [[1,c,H,W] for c in (14,1,9,4)]
            and all(t[i]['dtype'] == 'f16' for i in join['ins']) and down['f'] == [.25,.25]
            and down['i'][:2] == [1,0] and 'compact' not in down and warp['i'] == [0,1,1,0]
            and t[warp['ins'][0]]['dims'] == [2,7,H,W] and t[warp['ins'][1]]['dims'] == [2,H,W,2]
            and all(t[i]['dtype'] == 'f32' for i in warp['ins'])
            and [t[i]['dtype'] for i in (flatten['ins'][0], down['ins'][0], cast['outs'][0])] == ['f16','f32','f16'],
            'concaténation, mode du warp, ordre des Cast ou réduction D4 différents')
    return warp['name'], parent(warp, 1, 'Transpose')['name'], join['name'], cast['name'], blocks[3]['layers'][0]


def inject(module, emitter, folder):
    warp, transpose, join, cast, conv = verify_graph(module)
    lines = module.read_text().splitlines()
    def instruction(location, text):
        suffixes = op_locations(lines, location)
        return one((i for i,l in enumerate(lines) if text in l and l.endswith(suffixes)), location)
    gather = lines[instruction(warp, '"stablehlo.gather"')]
    args = SSA.findall(gather)
    require('slice_sizes = array<i64: 1, 7, 2, 2>' in gather and len(args) == 3, 'table des pixels inattendue')
    table = args[1]
    trans = lines[instruction(transpose, 'stablehlo.transpose')]
    grid = SSA.findall(trans)[0]
    require('dims = [0, 2, 3, 1]' in trans and '-> tensor<2x768x1280x2xf32>' in trans, 'grille NHW2 requise')
    *_, time, attrs, flow = SSA.findall(lines[instruction(join, 'stablehlo.concatenate')])
    site = instruction(cast, 'stablehlo.convert')
    output, _ = SSA.findall(lines[site])
    conv_input = SSA.findall(lines[instruction(conv, 'stablehlo.convolution')])[1]
    require(output == conv_input and 'tensor<1x28x192x320xf16>' in lines[site], 'sortie D4 non raccordée')
    fragment = folder / 'centresD4.mlir'
    subprocess.run([emitter, fragment], check=True)
    loc = lines[site].rsplit(' ', 1)[-1]
    types = ['tensor<2x7x768x1280xf32>', 'tensor<2x768x1280x2xf32>',
             *(f'tensor<1x{c}x768x1280xf16>' for c in (1,9,4))]
    lines[site] = (f'    {output} = func.call @centresD4({", ".join((table,grid,time,attrs,flow))}) : '
                   f'({", ".join(types)}) -> tensor<1x28x192x320xf16> {loc}')
    end = one((i for i,l in enumerate(lines) if l.startswith('  } loc(')), 'fin du graphe')
    lines.insert(end+1, private(fragment))
    return lines


def resident(lines):
    entry = one((i for i,l in enumerate(lines) if 'func.func @main(' in l), 'entrée')
    end = one((i for i,l in enumerate(lines) if l.lstrip().startswith('return ') and
               ': tensor<1x4x768x1280xf16>, tensor<1x1x768x1280xf16>' in l), 'sorties flot et masque')
    flow, mask = SSA.findall(lines[end])
    out = 'tensor<1x5x768x1280xf16>'
    lines[entry] = lines[entry].split(' -> ')[0] + f' -> {out} {{'
    return [*lines[:end], f'    %packed = stablehlo.concatenate {flow}, {mask}, dim = 1 : '
            f'(tensor<1x4x768x1280xf16>, tensor<1x1x768x1280xf16>) -> {out}', f'    return %packed : {out}', *lines[end+1:]]


def d4_thunks(cache):
    # Le dernier warp D1 commence après la seconde borne. Compter uniquement les
    # tampons produits entre la convolution de sortie de D8 et la première de D4.
    group = []
    matches = []
    for tag, message in executable_fields(cache):
        if tag != 13:
            continue
        thunk = dict(fields(message))
        if 25 in thunk:
            if group and group[-1]['output_shape'] == [1,192,320,28]:
                matches.append(group)
            group = []
        elif 36 in thunk:
            args = arguments(thunk[36])
            name = bytes(dict(fields(thunk[1]))[1]).decode()
            flags = bytes(dict(fields(thunk[36]))[2])
            require(len(args) == len(flags), 'métadonnées d’écriture du noyau incomplètes')
            # Un même tampon FP16 peut figurer en entrée puis en sortie, notamment
            # pour un add en place. Compter une fois chaque tranche réellement écrite.
            written = {}
            for arg, flag in zip(args, flags, strict=True):
                if flag:
                    address = (arg['allocation'], arg['offset'], arg['length'])
                    written[address] = arg
            group.append({'name': name, 'output_shape': args[-1]['shape'],
                          'written': list(written.values()),
                          'output_bytes': sum(a['length'] for a in written.values())})
    return one(matches, 'noyaux GPU avant le premier filtre du D4')


def outputs(folder):
    arrays = [np.fromfile(folder / (n+'.fp16'), dtype='<f2').reshape(5,H,W) for n in ('direct','compact')]
    require(all(np.isfinite(a).all() for a in arrays) and np.any(arrays[0][:4]), 'sorties non finies ou flot nul')
    return {'mots_différents': (arrays[0].view('u2') != arrays[1].view('u2')).sum(axis=(1,2)).tolist(),
            'max_abs': np.abs(arrays[0].astype('f4') - arrays[1].astype('f4')).max(axis=(1,2)).tolist(),
            'flot_max_pixels': [float(np.hypot(*arrays[0][i:i+2].astype('f4')).max()) for i in (0,2)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('module','emetteur','banc','plugin','entree','sortie'):
        parser.add_argument('--'+name, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument('--passes', type=int, default=80)
    parser.add_argument('--chauffe', type=int, default=15)
    a = parser.parse_args()
    require(a.entree.stat().st_size == 2*11*H*W and a.passes >= 2 and a.chauffe > 0, 'paire ou durée invalide')
    root = a.sortie
    root.mkdir(parents=True, exist_ok=False)
    direct = a.module.read_text().splitlines()
    compact = inject(a.module, a.emetteur, root)
    names = ['direct','compact']
    for n,lines in zip(names,(direct,compact),strict=True):
        (root/(n+'-lecteur.mlir')).write_text('\n'.join(lines)+'\n')
        (root/(n+'.mlir')).write_text('\n'.join(resident(lines))+'\n')
    shutil.copyfile(a.entree, root/'entree.fp16')
    case = {'variants': names, 'inputs': [{'file':'entree.fp16', 'shape':[1,11,H,W]}], 'output':[1,5,H,W]}
    (root/'case.json').write_text(json.dumps(case)+'\n')
    env = cuda_environment(a.plugin)
    report = {'rounds': [], 'memory_bytes': {}, 'XLA_FLAGS':env['XLA_FLAGS'],
              'sha256': {str(p):digest(p) for p in (a.module,Path(str(a.module)+'.kzir'),a.entree,a.emetteur,a.banc,a.plugin)}}
    with tempfile.TemporaryDirectory(dir=root) as tmp, (root/'pjrt.tsv').open('w') as stream:
        subprocess.run([a.banc,'measure-fragment',a.plugin,root,str(a.passes),str(a.chauffe)],stdout=stream,
                       stderr=subprocess.STDOUT,check=True,env={**env,'TMPDIR':tmp})
    records(a,(root/'pjrt.tsv').read_text(),report,names)
    binaries = [one(root.glob(n+'.mlir.*.0.pjrt'),n) for n in names]
    plans = [convolution_plans(p) for p in binaries]
    report['plans'] = {'total':list(map(len,plans)), 'identiques':sum(plans[1].get(k)==v for k,v in plans[0].items())}
    report['sorties'] = outputs(root)
    report['thunks_d4'] = {name:d4_thunks(binary) for name,binary in zip(names,binaries,strict=True)}
    (root/'rapport.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')


if __name__ == '__main__':
    with essai_exclusif():
        main()
