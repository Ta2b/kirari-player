"""Resolve the deployed ONNX layer contracts at explicit video geometries."""

import argparse
import gc
import json
import sys
from pathlib import Path

import onnx
import numpy as np
import onnxruntime as ort
from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

from extrait_convolutions import INVENTORY
from inventaire_convolutions import HERE, ROOT, collect, sha


SPAN_RECEIPT = HERE / 'span/span-convolutions.json'


def input_shape(model_id, port):
    family, name = model_id.split('/')
    if family == 'onnx':
        return [1, 3, 1080, 1920]
    if family == 'temporalfix':
        return [1, 21, 540, 960]
    if name.startswith('rife_v'):
        return [1, 11, 1088, 1920]
    if name == 'distil_drba_v2_lite_s05.onnx':
        return [1, 7, 2176, 3840]
    if name == 'distil_drba_v2_lite.onnx':
        return [1, 7, 1088, 1920]
    if name.startswith('gmfss_') and '_pair.onnx' in name:
        return [1, 6, 1152, 1920]
    if name == 'gmfss_fortuna_union_fusion.onnx':
        if port.startswith('half'):
            return [1, 3, 576, 960]
        if port == 'time':
            return [1, 1, 1, 1]
        if port.startswith('warped'):
            level = int(port.rsplit('_', 1)[1])
            scale = 2 ** (level - 1)
            return [1, (67, 128, 192)[level - 1], 576 // scale, 960 // scale]
    raise ValueError(f'Entrée sans profil : {model_id}/{port}')


def fixed_port(port):
    shape = port.get('shape')
    return bool(shape and all(isinstance(d, int) and d > 0 for d in shape))


def runtime_shape_values(content, rows, pins):
    sys.path.insert(0, str(ROOT / 'tools/bench/qualite'))
    from fp32 import promote

    lifted = promote(content)
    graph = lifted.graph
    names = list(dict.fromkeys(row[port][0]['name'] for row in rows for port in ('inputs', 'outputs')))
    del graph.output[:]
    outputs = {}
    for index, name in enumerate(names):
        output = f'__kirari_shape_{index}'
        graph.node.append(onnx.helper.make_node('Shape', [name], [output]))
        graph.output.append(onnx.helper.make_tensor_value_info(output, onnx.TensorProto.INT64, [4]))
        outputs[name] = output
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(lifted.SerializeToString(), options, providers=['CPUExecutionProvider'])
    if session.get_providers() != ['CPUExecutionProvider']:
        raise ValueError('Fournisseur ORT différent')
    feeds = {port.name: np.zeros(pins[port.name], dtype=np.float32) for port in graph.input}
    values = session.run(list(outputs.values()), feeds)
    fixed = dict(zip(names, (list(map(int, shape)) for shape in values), strict=True))
    for name, shape in fixed.items():
        if len(shape) != 4 or min(shape) < 1:
            raise ValueError(f'Forme runtime incohérente : {name}')
    return {row['id']: {'input': fixed[row['inputs'][0]['name']], 'output': fixed[row['outputs'][0]['name']]}
            for row in rows}


def infer(model, descriptor, runtime_shapes=False):
    path = Path(model['path'])
    if sha(path) != model['sha256']:
        raise ValueError(f'Modèle déployé modifié : {path}')
    content = onnx.load(path)
    pins = {}
    for port in content.graph.input:
        pins[port.name] = input_shape(model['id'], port.name)
        tensor = port.type.tensor_type
        if len(tensor.shape.dim) != len(pins[port.name]):
            raise ValueError(f'Rang du profil différent : {path}/{port.name}')
        for dim, value in zip(tensor.shape.dim, pins[port.name], strict=True):
            if dim.HasField('dim_value') and dim.dim_value > 0 and dim.dim_value != value:
                raise ValueError(f'Dimension statique différente : {path}/{port.name}')
            dim.dim_value = value
    try:
        inferred = onnx.shape_inference.infer_shapes(content, check_type=True, strict_mode=True)
        rows = list(collect(inferred.graph, model['id'], 'graph'))
        method = 'onnx_strict'
    except onnx.shape_inference.InferenceError:
        rows = []
        method = None
    error = None
    if not rows or any(not fixed_port(row['inputs'][0]) or not fixed_port(row['outputs'][0]) for row in rows):
        try:
            inferred = SymbolicShapeInference.infer_shapes(content, auto_merge=True, guess_output_rank=False)
            symbolic = list(collect(inferred.graph, model['id'], 'graph'))
            if sum(fixed_port(r['inputs'][0]) and fixed_port(r['outputs'][0]) for r in symbolic) >= sum(
                    fixed_port(r['inputs'][0]) and fixed_port(r['outputs'][0]) for r in rows):
                rows = symbolic
                method = 'onnxruntime_symbolic'
        except (ValueError, RuntimeError, AssertionError, IndexError, KeyError, TypeError) as exc:
            error = str(exc)
    if not rows:
        rows = list(collect(content.graph, model['id'], 'graph'))
        method = 'onnx_declared'
    prior = {r['id']: r for r in descriptor}
    fixed = {}
    for row in rows:
        previous = prior[row['id']]
        if row['name'] != previous['name'] or row['op'] != previous['op'] or row['parameters'] != previous['parameters']:
            raise ValueError(f'Convolution ou paramètres modifiés : {row["id"]}')
        if fixed_port(row['inputs'][0]) and fixed_port(row['outputs'][0]):
            fixed[row['id']] = {'input': row['inputs'][0]['shape'], 'output': row['outputs'][0]['shape']}
    if len(rows) != len(prior):
        raise ValueError(f'Convolutions omises : {model["id"]}')
    if SPAN_RECEIPT.exists():
        span = json.loads(SPAN_RECEIPT.read_text())['models']
        witness = next((record for record in span.values() if record['sha256'] == model['sha256']), None)
        if witness:
            nodes = {entry['node']: entry for entry in witness['convolutions']}
            if len(nodes) != len(rows):
                raise ValueError('Inventaire SPAN incomplet')
            for row in rows:
                entry = nodes[row['name']]
                if row['parameters'][row['weight_name']]['sha256'] != entry['weights']['sha256']:
                    raise ValueError(f'Poids SPAN différents : {row["name"]}')
                fixed[row['id']] = {'input': entry['input']['shape_nchw'], 'output': entry['output']['shape_nchw']}
            method = 'span_1080p_node_receipt'
            error = None
    if runtime_shapes and len(fixed) != len(rows):
        fixed = runtime_shape_values(content, rows, pins)
        method = 'onnxruntime_cpu_shape_outputs'
        error = None
    return {'pins': pins, 'method': method, 'error': error, 'fixed': fixed, 'count': len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=HERE / 'formes-lecture-v1.json', type=Path)
    parser.add_argument('--runtime-shapes', action='store_true')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Répertoire de résultat déjà présent')
    inv = json.loads(INVENTORY.read_text())
    report = {}
    fixed = 0
    for model in inv['graphs']:
        model_id = model['id']
        rows = [r for r in inv['convolutions'] if r['model'] == model_id]
        result = infer(model, rows, runtime_shapes=args.runtime_shapes)
        report[model_id] = result
        fixed += len(result['fixed'])
        print(f'{model_id}: {len(result["fixed"])}/{result["count"]} formes', flush=True)
        gc.collect()
    args.out.write_text(json.dumps({'inventory_sha256': sha(INVENTORY), 'models': report, 'fixed_launches': fixed,
                                    'scope': 'Profils vidéo explicites, géométrie des opérateurs et poids préservés.'},
                                   ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
