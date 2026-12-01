#!/usr/bin/env python3
"""Rejoue les formes des vrais Expand TemporalFix et produit les dispatchs de validation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from expand_recipe import plan_expand


SHAPE_CONTROLS = {
    'Expand': (1,), 'ReduceSum': (1,), 'Reshape': (1,), 'Resize': (2, 3),
    'Slice': (1, 2, 3, 4), 'Unsqueeze': (1,),
}
SHAPE_FROM_INPUTS = {
    'Add', 'Cast', 'Clip', 'Concat', 'Conv', 'CumSum', 'Div', 'Gather', 'GridSample',
    'LeakyRelu', 'Mul', 'Reciprocal', 'Shape', 'Sub', 'Transpose', *SHAPE_CONTROLS,
}


def fixed_shapes(graph):
    external = {port.name for port in graph.input}
    values = {initializer.name for initializer in graph.initializer if initializer.name not in external}
    shapes = set(values)
    for port in graph.input:
        tensor = port.type.tensor_type
        if tensor.HasField('shape') and all(dim.HasField('dim_value') for dim in tensor.shape.dim):
            shapes.add(port.name)
    for node in graph.node:
        if node.domain not in ('', 'ai.onnx'):
            continue
        op = node.op_type
        inputs = {name for name in node.input if name}
        controls = {node.input[i] for i in SHAPE_CONTROLS.get(op, ()) if i < len(node.input) and node.input[i]}
        if op == 'Constant':
            values.update(node.output)
            shapes.update(node.output)
        elif op in SHAPE_FROM_INPUTS and inputs <= shapes and controls <= values:
            shapes.update(node.output)
            if op == 'Shape' or inputs <= values:
                values.update(node.output)
    return shapes, values


def shape_taps(model):
    graph = model.graph
    fixed_shape, fixed_value = fixed_shapes(graph)
    annotations = onnx.shape_inference.infer_shapes(model, check_type=True).graph
    values = {item.name: item.type.tensor_type for item in
              [*annotations.input, *annotations.output, *annotations.value_info]}
    names = {*values, *(initializer.name for initializer in graph.initializer)}
    names.update(name for node in graph.node for name in [*node.input, *node.output])
    taps = []
    output_names = []
    for node in tuple(graph.node):
        if node.op_type != 'Expand' or node.domain not in ('', 'ai.onnx'):
            continue
        x, target = node.input
        y, = node.output
        src_type = values[x].elem_type
        if src_type not in (onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT):
            raise ValueError(f'Type Expand hors contrat {node.name}')
        if src_type != values[y].elem_type:
            raise ValueError(f'Types Expand différents {node.name}')
        taps.append({'node': node.name, 'source': x, 'shape': target, 'destination': y, 'type': src_type,
                     'static_profile': x in fixed_shape and target in fixed_value and y in fixed_shape})
        for kind, source in [('Shape', x), ('Identity', target), ('Shape', y)]:
            name = f'kirari_expand_shape_{len(output_names)}'
            if name in names:
                raise ValueError(f'Collision d’un tap {name}')
            graph.node.append(onnx.helper.make_node(kind, [source], [name]))
            output_names.append(name)
    if not taps:
        raise ValueError('Aucun Expand dans ce graphe')
    del graph.output[:]
    graph.output.extend(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.INT64, [None])
                        for name in output_names)
    onnx.checker.check_model(model)
    return taps, output_names


def trace(source):
    data = source.read_bytes()
    model = onnx.load_model_from_string(data)
    taps, output_names = shape_taps(model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), opts, providers=['CPUExecutionProvider'])
    port, = session.get_inputs()
    if session.get_providers() != ['CPUExecutionProvider'] or port.type != 'tensor(float16)' or any(
        not isinstance(dim, int) or dim <= 0 for dim in port.shape
    ):
        raise ValueError('Entrée TemporalFix FP16 statique attendue')
    probes = (np.zeros(port.shape, dtype=np.float16),
              np.random.default_rng(746).random(port.shape, dtype=np.float32).astype(np.float16))
    runs = [session.run(output_names, {port.name: probe}) for probe in probes]
    for a, b in zip(*runs, strict=True):
        if not np.array_equal(a, b):
            raise ValueError('Les deux entrées donnent des formes différentes')
    for i, tap in enumerate(taps):
        inputs, requested, outputs = (tuple(array.tolist()) for array in runs[0][3 * i:3 * i + 3])
        predicted, push, grid = plan_expand(inputs, requested)
        if predicted != outputs:
            raise ValueError(f'Forme différente de l’oracle ONNX {tap["node"]}')
        tap.update(inputs=inputs, requested=requested, outputs=outputs, grid=grid, push_le=push.hex(),
                   shader='expand16' if tap['type'] == onnx.TensorProto.FLOAT16 else 'expand32')
    return {'model_sha256': hashlib.sha256(data).hexdigest(),
            'input_shape': port.shape, 'inputs_sha256': [hashlib.sha256(probe.tobytes()).hexdigest() for probe in probes],
            'ort': ort.__version__, 'scope': 'Contrats observés sur deux entrées CPU au profil fixé',
            'dispatches': taps}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = trace(args.source)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(f'{len(result["dispatches"])} formes Expand valides')
