#!/usr/bin/env python3
"""Compare la fin réellement tracée du 4.22 lite avec un épilogue Zig qui adresse chaque composant en NCHW.

Le mode de préparation produit deux réseaux entiers, chacun avec les deux sorties du lecteur,
et conserve leurs filtres et leur flot antérieur. L'option de compilation écrit leurs exécutables
PJRT pour y lire les allocations et les fusions retenues par XLA.

Pour construire l'émetteur dans le SDK épinglé, copier les fichiers du répertoire
tete_rife422 et src/gpu/zml/sdk/trace.zig dans un même paquet Bazel du SDK,
puis construire sa cible :tete avec --config=release.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

from couche_span import cuda_environment, digest
from d2_rife import read_case
from serie import essai_exclusif


def require(ok, message):
    if not ok:
        raise ValueError(message)


def head(source):
    graph, _ = read_case(Path(str(source) + '.kzir'))
    tensors = graph['tensors']
    blocks = [n for n in graph['nodes'] if n['op'] == 'KirariIFBlock']
    require(graph['family'] == 'motion' and graph['io'] == 'f16' and len(graph['inputs']) == 1
            and [tensors[n['ins'][1]]['dims'][0] for n in blocks] == [96, 64, 32, 16],
            'quatre groupes du 4.22 lite FP16 requis')
    shape = tensors[graph['inputs'][0]]['dims']
    require(shape[:2] == [1, 11] and len(shape) == 4 and [tensors[o]['dims'][1] for o in graph['outputs']] == [4, 1],
            'entrée du lecteur et deux sorties mouvement requises')
    h, w = shape[-2:]
    require(h % 4 == w % 4 == 0 and [tensors[i]['dims'] for i in blocks[-1]['ins'][-2:]] == [[32, 20, 4, 4], [20]]
            and blocks[-1]['i'][1] == 1, 'tête finale réduite et polyphase requise')
    text = source.read_text()
    start = list(re.finditer(r'^    (%\w+) = stablehlo\.convolution\((%\w+), (%\w+)\)(.*)\n', text, re.M))[-1]
    require(f'tensor<1x80x{h//4+1}x{w//4+1}xf16>' in start[4] and 'tensor<80x32x2x2xf16>' in start[4], 'convolution polyphase finale attendue')
    result = text.index('    return ', start.end())
    done = text.index('\n', result)
    ops = [re.fullmatch(r'    (%\w+) = stablehlo\.(\w+) (.*)', l) for l in text[start.end():result].splitlines()]
    require(all(ops) and [m[2] for m in ops] == ['reshape','transpose','reshape','slice','reshape','slice','reshape',
             'broadcast_in_dim','add','reshape','transpose','reshape','slice','slice','add','logistic'],
            'les seuls consommateurs doivent être deux CRD ×2, leur crop, le biais, Split, Add et Sigmoid')
    values = [re.findall(r'%\w+', m[3]) for m in ops]
    dest = [m[1] for m in ops]
    require(values[:7] == [[start[1]], *[[x] for x in dest[:6]]]
            and ops[1][3].split(' : ')[0].endswith('dims = [0, 1, 4, 2, 5, 3]')
            and ops[10][3].split(' : ')[0].endswith('dims = [0, 1, 4, 2, 5, 3]')
            and f'[0:1, 0:20, 1:{h//2+1}, 0:{w//2+2}]' in ops[3][3]
            and f'[0:1, 0:20, 0:{h//2}, 1:{w//2+1}]' in ops[5][3]
            and len(values[7]) == 1 and 'dims = [1] : (tensor<20xf16>)' in ops[7][3]
            and values[8:14] == [[dest[6],dest[7]], [dest[8]], [dest[9]], [dest[10]], [dest[11]], [dest[11]]]
            and f'[0:1, 0:4, 0:{h}, 0:{w}]' in ops[12][3] and f'[0:1, 4:5, 0:{h}, 0:{w}]' in ops[13][3]
            and len(values[14]) == 2 and values[14][1] == dest[12] and values[15] == [dest[13]]
            and re.findall(r'%\w+', text[result:done]) == dest[14:16], 'arêtes, ordre CRD ou croppages inattendus')
    return h, w, text, start, done, values[7][0], values[14][0], ops[14][0]


def prepare(source, emitter, out, static_delta):
    h, w, text, conv, done, bias, base, addition = head(source)
    out.mkdir(parents=True, exist_ok=False)
    helper = out / 'epilogue.mlir'
    options = ['--flot-precedent'] if static_delta else []
    subprocess.run([emitter, str(h), str(w), helper, *options], check=True)
    fn = re.search(r'^  func.func @main\(.*?^  }', helper.read_text(), re.S | re.M)
    require(fn, 'fonction du frontal ZML absente')
    function = re.sub(r' loc\(#loc\d*\)', '', fn[0]).replace(
        'func.func @main(', 'func.func private @composants(', 1)
    flow = f'tensor<1x4x{h}x{w}xf16>'
    close = text.index('\n  }', done) + len('\n  }')
    (out / 'direct.mlir').write_text(text)
    if static_delta:
        # Conserve les deux shuffles, le crop, le biais et le masque, tels que le SDK les a émis.
        # Seule la provenance du premier opérande de l'addition de flot change.
        call = f'    %tete = func.call @composants({base}) : ({flow}) -> {flow}\n'
        require(text.count(addition) == 1, 'addition finale ambiguë')
        replacement = text[:close].replace(addition, call + addition.replace('add ' + base + ',', 'add %tete,', 1))
    else:
        low = f'tensor<1x80x{h//4+1}x{w//4+1}xf16>'
        mask = f'tensor<1x1x{h}x{w}xf16>'
        call = (f'    %tete:2 = func.call @composants({conv[1]}, {bias}, {base}) : '
                f'({low}, tensor<20xf16>, {flow}) -> ({flow}, {mask})\n'
                f'    return %tete#0, %tete#1 : {flow}, {mask}')
        replacement = text[:conv.end()] + call + text[done:close]
    (out / 'composants.mlir').write_text(replacement + '\n' + function + text[close:])
    # Le mode 0/0 compile sans appeler le runner à sortie unique. Les deux sorties du vrai réseau
    # restent séparées, avec les dispositions du lecteur dans les exécutables inspectés.
    case = {'variants': ['direct', 'composants'],
            'inputs': [{'shape': [1, 11, h, w], 'file': 'inutilise.fp16'}],
            'output': [1, 4, h, w]}
    (out / 'case.json').write_text(json.dumps(case) + '\n')
    return {'direct': digest(source), 'kzir': digest(Path(str(source) + '.kzir')),
            'composants': digest(out / 'composants.mlir'), 'emetteur': digest(emitter),
            'delta_statique': static_delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='module SDK chargé et .kzir frère')
    parser.add_argument('--emetteur', type=Path, required=True)
    parser.add_argument('--sortie', type=Path, required=True)
    parser.add_argument('--banc', type=Path, help='span_layer avec mode 0/0 de compilation seule')
    parser.add_argument('--plugin', type=Path, help='greffon PJRT CUDA')
    parser.add_argument('--delta-statique', action='store_true',
                        help='adresser uniquement le flot antérieur et conserver les deux CRD statiques')
    args = parser.parse_args()
    if bool(args.banc) != bool(args.plugin):
        parser.error('indiquer --banc et --plugin ensemble')
    with essai_exclusif():
        provenance = prepare(args.source, args.emetteur.resolve(), args.sortie, args.delta_statique)
        if args.banc:
            provenance.update(banc=digest(args.banc), plugin=digest(args.plugin))
        (args.sortie / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        if args.banc:
            with (args.sortie / 'compilation.log').open('w') as log:
                subprocess.run([args.banc, 'measure-fragment', args.plugin, args.sortie, '0', '0'],
                               env=cuda_environment(args.plugin), stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
