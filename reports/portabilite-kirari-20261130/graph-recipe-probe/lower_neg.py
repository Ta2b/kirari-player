#!/usr/bin/env python3
"""Abaisse Neg flottant vers le Mul déjà pris en charge par Kirari Vulkan."""

import argparse
import hashlib
import json
from pathlib import Path

import onnx


FLOATS = {onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE}


def lower(model):
    shapes = onnx.shape_inference.infer_shapes(model, check_type=True).graph
    desc = {value.name: value.type.tensor_type.elem_type
            for value in [*shapes.input, *shapes.output, *shapes.value_info]}
    names = set(desc) | {value.name for value in model.graph.initializer}
    names.update(name for node in model.graph.node for name in [*node.input, *node.output])
    constants = {}
    converted = []
    for node in model.graph.node:
        if node.op_type != 'Neg' or node.domain not in ('', 'ai.onnx'):
            continue
        if (len(node.input) != 1 or len(node.output) != 1 or node.attribute or
                desc.get(node.input[0]) not in FLOATS or desc.get(node.input[0]) != desc.get(node.output[0])):
            raise ValueError(f'Neg hors contrat flottant : {node.name or node.output[0]}')
        dtype = desc[node.input[0]]
        if dtype not in constants:
            name = f'kirari_vulkan_neg_f{dtype}'
            while name in names:
                name += '_'
            names.add(name)
            constants[dtype] = name
            model.graph.initializer.append(onnx.helper.make_tensor(name, dtype, [], [-1.0]))
        node.op_type = 'Mul'
        node.input.append(constants[dtype])
        converted.append({'node': node.name, 'input': node.input[0], 'output': node.output[0], 'type': dtype})
    onnx.checker.check_model(model)
    return converted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    encoded = args.source.read_bytes()
    model = onnx.load_model_from_string(encoded)
    converted = lower(model)
    if not converted:
        raise SystemExit('Aucun Neg flottant à abaisser')
    args.out.mkdir()
    transformed = model.SerializeToString()
    (args.out / args.source.name).write_bytes(transformed)
    (args.out / 'neg.json').write_text(json.dumps({
        'source_sha256': hashlib.sha256(encoded).hexdigest(),
        'output_sha256': hashlib.sha256(transformed).hexdigest(),
        'lowering': 'Mul par −1 scalaire du type exact',
        'operations': converted,
    }, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
