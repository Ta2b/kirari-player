"""Dériver un morceau convolutif RIFE à plusieurs instants indépendants.

Ce banc ne change que N. Les modèles contenant réduction, shuffle ou mélange
entre lots sont refusés plutôt que supposés indépendants.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import onnx


def batch_model(model, count):
    if not 2 <= count <= 8:
        raise ValueError('nombre d’instants non qualifié')
    allowed = {'Conv', 'ConvTranspose', 'LeakyRelu', 'Add', 'Mul'}
    if any(node.domain or node.op_type not in allowed for node in model.graph.node):
        raise ValueError('opérateur hors du contrat convolutif indépendant')
    out = onnx.shape_inference.infer_shapes(deepcopy(model))
    if len(out.graph.input) != 1 or len(out.graph.output) != 1:
        raise ValueError('une entrée et une sortie requises')
    for value in (*out.graph.input, *out.graph.output):
        dims = value.type.tensor_type.shape.dim
        if len(dims) != 4 or dims[0].dim_value != 1 or min(d.dim_value for d in dims) <= 0:
            raise ValueError('morceau statique NCHW, lot 1 requis')
        dims[0].dim_value = count
    del out.graph.value_info[:]
    return onnx.shape_inference.infer_shapes(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--batch', type=int, default=2)
    args = parser.parse_args()
    if args.destination.exists() or args.destination.resolve() == args.source.resolve():
        parser.error('la destination doit être un nouveau fichier')
    changed = batch_model(onnx.load(args.source), args.batch)
    onnx.checker.check_model(changed)
    onnx.save(changed, args.destination)


if __name__ == '__main__':
    main()
