"""List every deployed ONNX convolution and its conversion routes."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import onnx
from onnx import AttributeProto, TensorProto, numpy_helper

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODELS = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130/cert-exact-stage/stage/models'
OPS = {'Conv', 'ConvTranspose', 'ConvInteger', 'QLinearConv', 'FusedConv', 'NhwcConv'}
METHODS = {
    'cuda_graph_recipe': 'recette des dispatchs CUDA à la frontière native',
    'glsl': 'génération GLSL et SPIR-V depuis les paramètres',
    'slang': 'génération Slang depuis les paramètres',
    'slang_rhi': 'exécution Slang sur une file Vulkan importée',
    'cubecl': 'abaissement du noyau en CubeCL',
    'syclomatic_adaptivecpp': 'traduction de la source CUDA',
    'mlir': 'abaissement convolution en MLIR puis SPIR-V',
    'polygeist': 'abaissement de la source CUDA en MLIR',
    'triton_vulkan': 'Triton vers SPIR-V',
    'ncnn': 'import ONNX puis backend Vulkan NCNN',
    'mnn': 'import ONNX puis backend Vulkan MNN',
    'iree': 'import ONNX/TOSA puis backend Vulkan IREE',
    'tvm': 'import ONNX puis codegen Vulkan TVM',
    'burn': 'import ONNX puis backend GPU Burn',
    'hipify': 'conversion de la source CUDA vers HIP',
    'arm_ml_sdk': 'conversion ONNX vers Arm ML Vulkan',
    'crosstl': 'conversion de la source CUDA en shader',
    'luisacompute': 'abaissement du noyau dans LuisaCompute',
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def describe_value(value):
    tensor = value.type.tensor_type
    shape = None
    if tensor.HasField('shape'):
        shape = [d.dim_value if d.HasField('dim_value') else d.dim_param or None for d in tensor.shape.dim]
    return {'dtype': TensorProto.DataType.Name(tensor.elem_type), 'shape': shape}


def parameter(tensor):
    array = numpy_helper.to_array(tensor)
    return {'dtype': TensorProto.DataType.Name(tensor.data_type), 'shape': list(tensor.dims),
            'sha256': hashlib.sha256(array.tobytes(order='C')).hexdigest()}


def attribute_value(value):
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, (tuple, list)):
        return [attribute_value(item) for item in value]
    if isinstance(value, (int, float, str)):
        return value
    raise TypeError(f'Attribut ONNX non sérialisable : {type(value)}')


def collect(graph, model_id, route, inherited=None):
    types, constants = (dict(table) for table in inherited) if inherited else ({}, {})
    types.update((value.name, describe_value(value)) for value in (*graph.input, *graph.output, *graph.value_info))
    constants.update((tensor.name, tensor) for tensor in graph.initializer)
    for node in graph.node:
        if node.op_type == 'Constant' and node.output:
            for attr in node.attribute:
                if attr.name == 'value' and attr.type == AttributeProto.TENSOR:
                    constants[node.output[0]] = attr.t
    for index, node in enumerate(graph.node):
        location = f'{route}/{index}'
        if node.op_type in OPS:
            weight_name = node.input[3 if node.op_type == 'QLinearConv' else 1]
            weight = constants.get(weight_name)
            attrs = {a.name: attribute_value(onnx.helper.get_attribute_value(a)) for a in node.attribute}
            kernel = list(weight.dims[2:]) if weight is not None else attrs.get('kernel_shape')
            if kernel is not None:
                rank = len(kernel)
                attrs.setdefault('kernel_shape', kernel)
                attrs.setdefault('strides', [1] * rank)
                attrs.setdefault('dilations', [1] * rank)
                attrs.setdefault('pads', [0] * (2 * rank))
            attrs.setdefault('group', 1)
            attrs.setdefault('auto_pad', 'NOTSET')
            yield {'id': f'{model_id}:{location}', 'model': model_id, 'location': location, 'name': node.name,
                   'op': node.op_type, 'domain': node.domain or 'ai.onnx', 'attributes': attrs,
                   'inputs': [{'name': name, **types.get(name, {})} for name in node.input],
                   'outputs': [{'name': name, **types.get(name, {})} for name in node.output],
                   'weight_name': weight_name,
                   'parameters': {name: parameter(constants[name]) for name in node.input[1:] if name in constants}}
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                yield from collect(attr.g, model_id, f'{location}.{attr.name}', (types, constants))
            if attr.type == AttributeProto.GRAPHS:
                for branch, nested in enumerate(attr.graphs):
                    yield from collect(nested, model_id, f'{location}.{attr.name}[{branch}]', (types, constants))


def inventory(models):
    files = sorted(models.glob('*/*.onnx'))
    if not files:
        raise ValueError('Aucun modèle ONNX dans le paquet')
    graphs, rows = [], []
    for path in files:
        name = path.relative_to(models).as_posix()
        source = onnx.load(path)
        try:
            graph = onnx.shape_inference.infer_shapes(source, check_type=True, strict_mode=True).graph
            shape_evidence = 'onnx_strict'
        except onnx.shape_inference.InferenceError as exc:
            graph = source.graph
            shape_evidence = f'onnx_declared: {exc}'
        convolutions = list(collect(graph, name, 'graph'))
        rows.extend(convolutions)
        graphs.append({'id': name, 'sha256': sha(path), 'path': str(path), 'shape_evidence': shape_evidence,
                       'convolutions': dict(Counter(row['op'] for row in convolutions)),
                       'opsets': {entry.domain or 'ai.onnx': entry.version for entry in source.opset_import}})
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Identifiants de convolution dupliqués')
    return graphs, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', default=MODELS, type=Path)
    parser.add_argument('--out', default=HERE / 'inventaire-onnx-v1', type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Répertoire de résultat déjà présent')
    graphs, rows = inventory(args.models.resolve())
    args.out.mkdir()
    summary = {'graphs': graphs, 'convolution_count': len(rows), 'operator_counts': dict(Counter(r['op'] for r in rows)),
               'technology_count': len(METHODS), 'scope': 'Nœuds ONNX distribués avant fusion et sélection du backend.'}
    files = {'summary.json': summary, 'convolutions.json': {'graphs': graphs, 'convolutions': rows},
             'methods.json': METHODS}
    for name, value in files.items():
        (args.out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    with (args.out / 'matrix.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'node', 'op', *METHODS])
        for row in rows:
            writer.writerow([row['id'], row['name'], row['op'], *['à exécuter'] * len(METHODS)])
    print(f'{len(graphs)} graphes, {len(rows)} convolutions ONNX, {len(METHODS)} méthodes à éprouver.')


if __name__ == '__main__':
    main()
