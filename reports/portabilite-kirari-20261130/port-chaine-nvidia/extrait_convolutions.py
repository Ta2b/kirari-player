"""Reproduce the exact one-operator ONNX jobs used by graph importers."""

import argparse
import hashlib
import json
from pathlib import Path

import onnx
from onnx import AttributeProto, TensorProto

from inventaire_convolutions import HERE, parameter, sha


INVENTORY = HERE / 'inventaire-onnx-v1/convolutions.json'


def locate(graph, location):
    head, *steps = location.split('/')
    if head != 'graph' or not steps:
        raise ValueError(f'Localisation ONNX invalide : {location}')
    constants = {}
    for step in steps:
        constants.update((p.name, p) for p in graph.initializer)
        for node in graph.node:
            if node.op_type == 'Constant' and node.output:
                for attr in node.attribute:
                    if attr.name == 'value' and attr.type == AttributeProto.TENSOR:
                        constant = TensorProto()
                        constant.CopyFrom(attr.t)
                        constant.name = node.output[0]
                        constants[constant.name] = constant
        index, separator, branch = step.partition('.')
        node = graph.node[int(index)]
        if not separator:
            continue
        name, bracket, ordinal = branch.partition('[')
        attr = next(a for a in node.attribute if a.name == name)
        graph = attr.graphs[int(ordinal.removesuffix(']'))] if bracket else attr.g
    return node, constants


def describe(declared, dtype, rank):
    shape = declared.get('shape')
    if shape is None:
        shape = [None] * rank
    kind = TensorProto.DataType.Value(declared['dtype']) if declared.get('dtype') else dtype
    return onnx.helper.make_tensor_value_info(declared['name'], kind, shape)


def extract(source, row):
    node, constants = locate(source.graph, row['location'])
    if node.name != row['name'] or node.op_type != row['op'] or node.op_type not in ('Conv', 'ConvTranspose'):
        raise ValueError(f'Convolution différente de l’inventaire : {row["id"]}')
    weights = constants[row['weight_name']]
    inputs = []
    initializers = []
    for port in row['inputs']:
        name = port['name']
        if not name:
            continue
        if name in constants:
            param = constants[name]
            if parameter(param) != row['parameters'][name]:
                raise ValueError(f'Poids ou biais modifié : {name}')
            initializers.append(param)
        else:
            inputs.append(describe(port, weights.data_type, len(weights.dims)))
    outputs = [describe(port, weights.data_type, len(weights.dims)) for port in row['outputs']]
    graph = onnx.helper.make_graph([node], 'kirari_convolution', inputs, outputs, initializer=initializers)
    model = onnx.helper.make_model(graph, ir_version=source.ir_version, opset_imports=source.opset_import,
                                   producer_name='kirari')
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, default=INVENTORY)
    parser.add_argument('--only', help='Identifiant exact du nœud à matérialiser')
    parser.add_argument('--onnx', type=Path, help='Destination du modèle demandé')
    parser.add_argument('--receipt', type=Path, default=HERE / 'extraction-onnx-v1.json')
    args = parser.parse_args()
    if bool(args.only) != bool(args.onnx):
        parser.error('--only et --onnx doivent être utilisés ensemble')
    if args.receipt.exists() or (args.onnx is not None and args.onnx.exists()):
        parser.error('Destinataire déjà présent')
    inv = json.loads(args.inventory.read_text())
    graphs = {g['id']: g for g in inv['graphs']}
    rows = [r for r in inv['convolutions'] if args.only is None or r['id'] == args.only]
    if not rows:
        parser.error('Identifiant de convolution absent')
    manifest = {}
    failures = {}
    for model_name in dict.fromkeys(row['model'] for row in rows):
        graph = graphs[model_name]
        path = Path(graph['path'])
        if sha(path) != graph['sha256']:
            raise ValueError(f'Modèle déployé modifié : {model_name}')
        source = onnx.load(path)
        for row in rows:
            if row['model'] != model_name:
                continue
            try:
                model = extract(source, row)
                payload = model.SerializeToString(deterministic=True)
                manifest[row['id']] = {'sha256': hashlib.sha256(payload).hexdigest(),
                                       'bytes': len(payload), 'onnx_checker': True}
                if args.onnx is not None:
                    args.onnx.write_bytes(payload)
            except (TypeError, KeyError, ValueError, onnx.checker.ValidationError, onnx.shape_inference.InferenceError) as exc:
                failures[row['id']] = str(exc)
    receipt = {'inventory_sha256': sha(args.inventory), 'validated': manifest, 'failures': failures,
               'scope': 'Extraction de chaque nœud au format ONNX, poids et attributs préservés.'}
    args.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(f'{len(manifest)}/{len(rows)} convolutions extraites et validées par ONNX, {len(failures)} refus.')
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
