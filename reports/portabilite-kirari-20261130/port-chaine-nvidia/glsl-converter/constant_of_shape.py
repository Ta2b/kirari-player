#!/usr/bin/env python3
"""Plie ConstantOfShape et les sélections de forme statiques pour l'import Vulkan RC11."""

import argparse
import copy
import functools
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

HERE = Path(__file__).resolve().parent
PORT = HERE.parent
ROOT = HERE.parents[3]
# Limite par constante du passage IR de Kirari et budget total du profil TemporalFix.
MAX_ELEMENTS = 1 << 22
MAX_BYTES = 8 << 20
MAX_SHAPE_VALUES = 64
SHAPE_LOGIC = {'Equal': np.equal, 'Where': np.where}
SMALL_SHAPE_OPS = {'Constant', 'Gather', 'Mul', 'Unsqueeze', 'Concat', 'Reshape', 'Add', 'Div', 'Sub', 'Cast', *SHAPE_LOGIC}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(node, op):
    return node.domain in ('', 'ai.onnx') and node.op_type == op


def static_dims(info):
    if not info.type.HasField('tensor_type') or not info.type.tensor_type.HasField('shape'):
        return None
    dims = info.type.tensor_type.shape.dim
    if any(not dim.HasField('dim_value') or dim.dim_value < 0 for dim in dims):
        return None
    return tuple(dim.dim_value for dim in dims)


def pin_inputs(model, pins):
    ports = {port.name: port for port in model.graph.input}
    need(pins.keys() <= ports.keys(), 'entree de profil inconnue')
    symbols = {}
    for key, shape in pins.items():
        dims = ports[key].type.tensor_type.shape.dim
        need(len(dims) == len(shape), f'rang de profil invalide : {key}')
        for dim, value in zip(dims, shape, strict=True):
            need(isinstance(value, int) and not isinstance(value, bool) and value >= 0 and
                 (not dim.HasField('dim_value') or dim.dim_value == value), f'dimension invalide : {key}')
            if dim.HasField('dim_param') and dim.dim_param:
                need(symbols.setdefault(dim.dim_param, value) == value, 'dimension symbolique incoherente')
            dim.dim_value = value


def shape_values(model, inferred):
    graph = model.graph
    inputs = {x.name for x in graph.input}
    initializers = {v.name: v for v in graph.initializer if v.name not in inputs}
    producers = {value: node for node in graph.node for value in node.output if value}
    opsets = {spec.domain: spec.version for spec in model.opset_import}
    types = {x.name: x for x in (*inferred.graph.value_info, *inferred.graph.input, *inferred.graph.output)}

    @functools.cache
    def value(name):
        if name in initializers:
            tensor = initializers[name]
            return numpy_helper.to_array(tensor) if math.prod(tensor.dims) <= MAX_SHAPE_VALUES else None
        node = producers.get(name)
        if node is None or node.domain not in ('', 'ai.onnx') or tuple(node.output) != (name,):
            return None
        if canonical(node, 'Shape'):
            source, = node.input
            info = types.get(source)
            dims = static_dims(info) if info is not None else None
            if dims is None and source in initializers:
                dims = tuple(initializers[source].dims)
            if dims is None:
                return None
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            return np.asarray(dims[slice(attrs.get('start'), attrs.get('end'))], dtype=np.int64)
        if node.op_type not in SMALL_SHAPE_OPS:
            return None
        info = types.get(name)
        dims = static_dims(info) if info is not None else None
        if dims is None or math.prod(dims) > MAX_SHAPE_VALUES:
            return None
        values = {dependency: value(dependency) for dependency in node.input if dependency}
        if any(x is None for x in values.values()):
            return None
        result, = ReferenceEvaluator(node, opsets=opsets).run(None, values)
        return result if isinstance(result, np.ndarray) and result.size <= MAX_SHAPE_VALUES else None

    return value, types, opsets


def specialize_inference(model):
    probe = copy.deepcopy(model)
    del probe.graph.value_info[:]
    return onnx.shape_inference.infer_shapes(probe, check_type=True, strict_mode=True, data_prop=True)


def replace_nodes(model, operators, replacements, *, discard_dead=False):
    kept = [node for node in model.graph.node if not (node.op_type in operators and
            node.domain in ('', 'ai.onnx') and node.output[0] in replacements)]
    retained = set(replacements)
    if discard_dead and not any(attr.type in (AttributeProto.GRAPH, AttributeProto.GRAPHS)
                               for node in kept for attr in node.attribute):
        used = {name for node in kept for name in node.input} | {output.name for output in model.graph.output}
        retained &= used
    del model.graph.node[:]
    model.graph.node.extend(kept)
    model.graph.initializer.extend(tensor for name, tensor in replacements.items() if name in retained)
    return retained


def fold_shape_logic(model, used):
    value, types, opsets = shape_values(model, specialize_inference(model))
    tensors, folded, unresolved = {}, [], []
    for node in model.graph.node:
        if node.op_type not in SHAPE_LOGIC or node.domain not in ('', 'ai.onnx'):
            continue
        label = node.name or node.output[0]
        args = [value(name) for name in node.input]
        result = value(node.output[0])
        if result is None or any(arg is None for arg in args) or used + result.nbytes > MAX_BYTES:
            unresolved.append({'node': label, 'op': node.op_type, 'reason': 'forme non prouvée ou hors budget'})
            continue
        computed = SHAPE_LOGIC[node.op_type](*args)
        oracle, = ReferenceEvaluator(node, opsets=opsets).run(None, dict(zip(node.input, args, strict=True)))
        need(computed.shape == oracle.shape == result.shape and computed.dtype == oracle.dtype == result.dtype and
             computed.tobytes() == oracle.tobytes() == result.tobytes(), f'sélection de forme différente : {label}')
        output, = node.output
        tensor = numpy_helper.from_array(computed, output)
        info = types[output]
        need(tensor.data_type == info.type.tensor_type.elem_type and computed.shape == static_dims(info) and
             numpy_helper.to_array(tensor).tobytes() == computed.tobytes(), f'constante de sélection différente : {label}')
        tensors[output] = tensor
        folded.append(dict(node=label, op=node.op_type, output=output, shape=list(computed.shape),
                           type=TensorProto.DataType.Name(tensor.data_type), bytes=computed.nbytes,
                           output_sha256=hashlib.sha256(computed.tobytes()).hexdigest()))
        used += computed.nbytes
    retained = replace_nodes(model, SHAPE_LOGIC, tensors, discard_dead=True)
    for row in folded:
        row['retained_initializer'] = row['output'] in retained
        if not row['retained_initializer']:
            used -= row['bytes']
    return dict(folded=folded, unresolved=unresolved), used


def fold(source, pins, *, shape_logic=False):
    """Retourne une copie specialisee et un recu par noeud resolu ou laisse dynamique."""
    onnx.checker.check_model(source)
    model = copy.deepcopy(source)
    pin_inputs(model, pins)
    value, types, opsets = shape_values(model, specialize_inference(model))
    replacements, unresolved = {}, []
    used = 0
    for node in model.graph.node:
        if not canonical(node, 'ConstantOfShape'):
            continue
        label = node.name or node.output[0]
        shape_vector = value(node.input[0])
        if shape_vector is None:
            unresolved.append({'node': label, 'reason': 'vecteur de forme non constant'})
            continue
        need(shape_vector.ndim == 1 and shape_vector.dtype == np.int64 and (shape_vector >= 0).all(),
             f'vecteur de forme invalide : {label}')
        shape = tuple(map(int, shape_vector))
        attr = next((a for a in node.attribute if a.name == 'value'), None)
        need(attr is None or attr.type == AttributeProto.TENSOR, f'attribut de remplissage invalide : {label}')
        fill = numpy_helper.to_array(attr.t) if attr is not None else np.zeros(1, dtype=np.float32)
        need(fill.shape == (1,), f'remplissage non scalaire : {label}')
        length = math.prod(shape)
        size = length * fill.dtype.itemsize
        if length > MAX_ELEMENTS or used + size > MAX_BYTES:
            unresolved.append({'node': label, 'reason': 'plafond de materialisation', 'elements': length, 'bytes': size})
            continue
        result = np.broadcast_to(fill.reshape(()), shape).copy()
        oracle, = ReferenceEvaluator(node, opsets=opsets).run(None, {node.input[0]: shape_vector})
        need(result.shape == oracle.shape and result.dtype == oracle.dtype and result.tobytes() == oracle.tobytes(),
             f'ConstantOfShape differe de la reference ONNX : {label}')
        out, = node.output
        tensor = numpy_helper.from_array(result, out)
        info = types.get(out)
        dims = static_dims(info) if info is not None else None
        need(dims == shape and info.type.tensor_type.elem_type == tensor.data_type,
             f'forme ou type inferes differents : {label}')
        need(numpy_helper.to_array(tensor).tobytes() == result.tobytes(), f'encodage du remplissage different : {label}')
        replacements[out] = (tensor, dict(node=label, output=out, shape_input=node.input[0], shape=list(shape),
            type=TensorProto.DataType.Name(tensor.data_type), elements=length, bytes=size,
            fill_hex=fill.tobytes().hex(), output_sha256=hashlib.sha256(result.tobytes()).hexdigest()))
        used += size

    original_initializers = [tensor.SerializeToString() for tensor in model.graph.initializer]
    replace_nodes(model, {'ConstantOfShape'}, {out: tensor for out, (tensor, _) in replacements.items()})
    logic = dict(folded=[], unresolved=[])
    if shape_logic:
        logic, used = fold_shape_logic(model, used)
    removed = {*replacements, *(row['output'] for row in logic['folded'])}
    expected_nodes = [node.SerializeToString() for node in source.graph.node if node.output[0] not in removed]
    need([node.SerializeToString() for node in model.graph.node] == expected_nodes and
         [t.SerializeToString() for t in model.graph.initializer[:len(original_initializers)]] == original_initializers,
         'un noeud conserve ou un poids historique a change')
    onnx.checker.check_model(model, full_check=True)
    record = dict(pins=pins, folded=[row for _, row in replacements.values()], unresolved=unresolved,
                  shape_logic=logic, original_weights_exact=True, kept_nodes_exact=True, added_constant_bytes=used)
    return model, record


def check_corpus(out):
    history = json.loads((PORT / 'import-kirari-full-v2/receipt.json').read_text())
    profiles = json.loads((PORT / 'formes-lecture-v2.json').read_text())['models']
    models = {}
    for row in history['rows']:
        if not row['graph'].startswith('temporalfix/'):
            continue
        models.setdefault(row['graph'], {})[row['mode']] = row
    need(len(models) == 3, 'les trois forces TemporalFix sont requises')
    summary = {}
    for key, modes in sorted(models.items()):
        r = modes['direct']
        binary, source, *_ = r['command']
        source = Path(source)
        need(sha(source) == r['sha256'] and sha(ROOT / binary) == history['binary_sha256'],
             'source TemporalFix ou importateur RC11 modifie')
        model, proof = fold(onnx.load(source), profiles[key]['pins'], shape_logic=True)
        need(len(proof['folded']) == 14 and not proof['unresolved'], 'ConstantOfShape inattendu sur TemporalFix')
        need(sorted(row['op'] for row in proof['shape_logic']['folded']) == ['Equal'] * 13 + ['Where'] * 13 and
             not proof['shape_logic']['unresolved'], 'sélection de forme inattendue sur TemporalFix')
        candidate = out / source.name
        onnx.save(model, candidate)
        imports = {}
        for variant, row in modes.items():
            binary, path, *flags = row['command']
            need(sha(path) == r['sha256'], 'les deux modes ne partent pas du meme modele')
            argv = [str(ROOT / binary), str(candidate), *flags]
            run = subprocess.run(argv, capture_output=True, text=True, timeout=30)
            log = out / f'{source.stem}.{variant}.log'
            log.write_text(run.stdout + run.stderr)
            imports[variant] = dict(argv=argv, exit=run.returncode, log=str(log), message=(run.stderr or run.stdout).strip().splitlines()[:1])
        summary[key] = dict(source=str(source), source_sha256=sha(source), output=str(candidate), output_sha256=sha(candidate),
                            **proof, rc11_import=imports)
        print(json.dumps({key: {'folded': len(proof['folded']), 'shape_logic': len(proof['shape_logic']['folded']),
                               'added_constant_bytes': proof['added_constant_bytes'],
                               'rc11_import': {k: v['message'] for k, v in imports.items()}}}), flush=True)
    return dict(importer_sha256=history['binary_sha256'], onnx=onnx.__version__, gpu_accessed=False, models=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = check_corpus(output)
    (output / 'receipt.json').write_text(json.dumps(result, indent=2) + '\n')
