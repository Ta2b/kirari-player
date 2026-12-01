"""Dériver une fin ConvTranspose 4×4/s2/p1 en Conv 3×3 + DepthToSpace DCR.

Le calcul mathématique est inchangé (quatre prises par phase, les autres poids
sont nuls) ; l'ordre d'accumulation peut changer. Graphes de recherche uniquement.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def rewrite(model):
    out = deepcopy(model)
    graph = out.graph
    candidates = [node for node in graph.node if node.op_type == 'ConvTranspose' and not node.domain]
    if len(candidates) != 1:
        raise ValueError('une unique ConvTranspose est requise')
    node = candidates[0]
    if node != graph.node[-1] or len(node.output) != 1 or len(node.input) != 3:
        raise ValueError('ConvTranspose finale avec biais requise')
    if node.output[0] not in {value.name for value in graph.output}:
        raise ValueError('la sortie de la ConvTranspose doit être une sortie du graphe')
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    expected = dict(kernel_shape=[4, 4], pads=[1, 1, 1, 1], strides=[2, 2],
                    dilations=[1, 1], group=1, auto_pad=b'NOTSET', output_padding=[0, 0])
    if any(name not in expected or value != expected[name] for name, value in attrs.items()):
        raise ValueError(f'paramètres de convolution transposée non pris en charge : {attrs}')
    if any(name not in attrs for name in ('pads', 'strides')):
        raise ValueError('le pas et le padding doivent être explicites')
    init = {value.name: value for value in graph.initializer}
    if node.input[1] not in init or node.input[2] not in init:
        raise ValueError('poids et biais constants requis')
    w, bias = (numpy_helper.to_array(init[name]) for name in node.input[1:])
    if w.ndim != 4 or w.shape[2:] != (4, 4) or bias.shape != (w.shape[1],):
        raise ValueError('forme des poids/biais inattendue')
    if w.dtype not in (np.float16, np.float32) or bias.dtype != w.dtype:
        raise ValueError('poids/biais FP16 ou FP32 requis')
    cin, cout = w.shape[:2]
    weights = np.zeros((4 * cout, cin, 3, 3), dtype=w.dtype)
    # y[2r+p,2c+q] reçoit x[r+dy,c+dx] * w[p+1-2dy, q+1-2dx].
    # DCR range les canaux intermédiaires par phase puis canal de sortie.
    for p in range(2):
        for q in range(2):
            phase = slice((2 * p + q) * cout, (2 * p + q + 1) * cout)
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    ky, kx = p + 1 - 2 * dy, q + 1 - 2 * dx
                    if 0 <= ky < 4 and 0 <= kx < 4:
                        weights[phase, :, dy + 1, dx + 1] = w[:, :, ky, kx].T
    stem = node.output[0] + '__subpixel'
    weight_name, bias_name, phases_name = (stem + suffix for suffix in ('_w', '_b', '_phases'))
    occupied = set(init) | {name for old in graph.node for name in (*old.input, *old.output)}
    if occupied.intersection((weight_name, bias_name, phases_name)):
        raise ValueError('collision de noms')
    x, old_w, old_b = node.input
    y = node.output[0]
    del graph.node[-1]
    graph.node.extend((helper.make_node('Conv', [x, weight_name, bias_name], [phases_name],
                                        name=stem + '_conv', kernel_shape=[3, 3], pads=[1] * 4),
                       helper.make_node('DepthToSpace', [phases_name], [y], name=stem + '_shuffle',
                                        blocksize=2, mode='DCR')))
    used = {name for n in graph.node for name in n.input} | {v.name for v in (*graph.input, *graph.output)}
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name in (old_w, old_b) and graph.initializer[i].name not in used:
            del graph.initializer[i]
    graph.initializer.extend((numpy_helper.from_array(weights, weight_name),
                              numpy_helper.from_array(np.tile(bias, 4), bias_name)))
    return onnx.shape_inference.infer_shapes(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve() or args.destination.exists():
        parser.error('la destination doit être un nouveau fichier')
    model = rewrite(onnx.load(args.source))
    onnx.checker.check_model(model)
    onnx.save(model, args.destination)


if __name__ == '__main__':
    main()
