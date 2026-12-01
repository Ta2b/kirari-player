"""Expose the six existing FP32 flow results without changing the GMFlow body."""

import gc
import os
from collections import Counter

import numpy as np
import onnx
from onnx import TensorProto

import probe as p


SOURCE = p.FULL / 'variant/model.onnx'
OUT = p.HERE / 'mixed-flow-cpu'
FLOWS = frozenset(p.mask.FLOW.values())
ORIGINAL_TYPE = TensorProto.FLOAT16
CASES = p.m3.CASE_NAMES


def build_variant():
    p.check(p.sha(SOURCE) == p.PIN[SOURCE], 'source full-control')
    model = onnx.load(SOURCE)
    graph = model.graph
    inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True).graph
    types = {v.name: v.type.tensor_type.elem_type for v in inferred.value_info}
    producers = {name: node for node in graph.node for name in node.output}
    consumers = Counter(name for node in graph.node for name in node.input)
    outputs = {v.name: v for v in graph.output}
    p.check(set(outputs) == set(p.m3.OUTPUTS) and len(FLOWS) == 6, 'neuf sorties dont six flots')
    boundaries = {}
    for role in sorted(FLOWS):
        value = outputs[role]
        node = producers[role]
        p.check(node.op_type == 'Cast' and len(node.input) == 1 and list(node.output) == [role], role)
        p.check(len(node.attribute) == 1 and node.attribute[0].name == 'to' and
                node.attribute[0].i == ORIGINAL_TYPE and value.type.tensor_type.elem_type == ORIGINAL_TYPE, role)
        source = node.input[0]
        p.check(types[source] == TensorProto.FLOAT and consumers[role] == 0, 'frontière externe ' + role)
        p.check(producers[source].op_type in ('Div', 'Mul'), 'origine arithmétique ' + role)
        boundaries[role] = {
            'value': source, 'producer': producers[source].name, 'boundary_node': node.name,
            'shape': list(p.m3.OUTPUTS[role]),
        }
        node.op_type = 'Identity'
        del node.attribute[:]
        value.type.tensor_type.elem_type = TensorProto.FLOAT
    onnx.checker.check_model(model, full_check=True)
    inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
    for value in inferred.graph.output:
        spec = value.type.tensor_type
        expected = TensorProto.FLOAT if value.name in FLOWS else ORIGINAL_TYPE
        p.check(spec.elem_type == expected and tuple(d.dim_value for d in spec.shape.dim) ==
                p.m3.OUTPUTS[value.name], 'binding ' + value.name)
    return model, boundaries


def infer(model, manifest, cases=CASES):
    session = p.mask.session(model)
    names = [v.name for v in session.get_outputs()]
    for case in cases:
        path = p.CPU / case / 'input.f16'
        p.check(p.sha(path) == manifest['cases'][case]['input_sha256'], case)
        frames = np.fromfile(path, '<f2').reshape(p.m3.SHAPE)
        arrays = dict(zip(names, session.run(names, {'frames': frames}), strict=True))
        for role, array in arrays.items():
            p.check(array.shape == p.m3.OUTPUTS[role] and np.isfinite(array).all(), case + '/' + role)
        yield case, arrays


def main():
    p.check(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'GPU masqué')
    p.check(not OUT.exists(), 'répertoire de résultat neuf')
    manifest_path = p.CPU / 'manifest.json'
    p.check(p.sha(manifest_path) == p.PIN[manifest_path], 'manifest oracle')
    manifest = p.load(manifest_path)
    model, boundaries = build_variant()
    OUT.mkdir()
    path = OUT / 'gmflow.xy-f32.onnx'
    onnx.save(model, path)
    del model
    old = {}
    for case, results in infer(str(SOURCE), manifest):
        p.check(all(a.dtype == np.dtype('<f2') for a in results.values()), case)
        old[case] = {role: p.mask.arr_sha(a) for role, a in results.items()}
        print(case, 'témoin CPU', flush=True)
    del results
    gc.collect()
    checks = {}
    for case, results in infer(str(path), manifest):
        checks[case] = {}
        for role, array in results.items():
            is_flow = role in FLOWS
            p.check(array.dtype == np.dtype('<f4' if is_flow else '<f2'), role)
            rounded = array.astype('<f2', copy=False)
            p.check(p.mask.arr_sha(rounded) == old[case][role], 'octets historiques CPU ' + case + '/' + role)
            row = {'old_cpu_binding_sha': old[case][role], 'binding_sha': p.mask.arr_sha(array)}
            if is_flow:
                entry = manifest['cases'][case]['outputs'][role]
                oracle_path = p.CPU / case / entry['file']
                p.check(p.sha(oracle_path) == entry['sha256'], 'oracle ' + role)
                oracle = np.fromfile(oracle_path, '<f4').reshape(array.shape)
                row.update(against_independent_fp32=p.mask.diff(oracle, array),
                           old_against_independent_fp32=p.mask.diff(oracle, rounded.astype('<f4')))
            checks[case][role] = row
        print(case, '9/9 octets CPU retrouvés après arrondi des flots', flush=True)
    p.dump(OUT / 'receipt.json', {
        'source_sha': p.PIN[SOURCE], 'model_sha': p.sha(path), 'model_bytes': path.stat().st_size,
        'cpu_provider': 'CPUExecutionProvider', 'boundaries': boundaries, 'cases': checks,
        'scope': 'Candidate privé. Comparaison ORT CPU. Aucun changement M3 ou lecteur.',
    })


if __name__ == '__main__':
    main()
