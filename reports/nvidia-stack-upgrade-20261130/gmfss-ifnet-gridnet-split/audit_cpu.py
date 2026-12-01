#!/usr/bin/env python3
"""Vérifie la coupe, ses poids exacts et les refus du protocole sans charger CUDA."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

import run as split


def rejects(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError('un contrat altéré a été accepté')


def audit_model(part, fixture):
    original, cut = (onnx.load(p) for p in (split.MODEL, part))
    onnx.checker.check_model(cut)
    names = ['half0', 'half1', 'time']
    for v, name in zip([*cut.graph.input, *cut.graph.output], [*names, split.MID], strict=True):
        ty = v.type.tensor_type
        assert v.name == name and ty.elem_type == onnx.TensorProto.FLOAT16
        assert tuple(d.dim_value for d in ty.shape.dim) == split.SHAPES.get(name, (1, 3, 576, 960))
    assert len(cut.graph.input) == 3 and len(cut.graph.output) == 1
    weights = {w.name: w for w in original.graph.initializer}
    assert cut.graph.initializer and all(w.name in weights and w == weights[w.name] for w in cut.graph.initializer)
    audit_nodes = {tuple(n.output): n for n in original.graph.node}
    assert all(n == audit_nodes[tuple(n.output)] for n in cut.graph.node)
    assert not any('fusionnet' in n.name.lower() or 'residual_model' in n.name.lower() for n in cut.graph.node)

    sys.path.insert(0, str(split.ROOT / 'tools/bench/qualite'))
    from fp32 import promote

    session_opts = ort.SessionOptions()
    session_opts.intra_op_num_threads = 5
    session_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(promote(cut).SerializeToString(), sess_options=session_opts,
                                   providers=['CPUExecutionProvider'])
    inputs = {name: np.fromfile(fixture[0] / f'{name}.f16', dtype='<f2').reshape(split.SHAPES[name]).astype('f4')
              for name in names}
    assert inputs['time'].item() == 0.5 and session.get_providers() == ['CPUExecutionProvider']
    actual, = session.run([split.MID], inputs)
    former = split.PRIOR / 'gridnet-oracle-v2/ifnet.f32'
    split.attest(former, '707ee3a76b8b3cd2558ce6e6e4ca18360bcda4452f8c7dd51e93732e291ef4df', actual.nbytes)
    expected = np.fromfile(former, '<f4').reshape(actual.shape)
    assert actual.shape == (1, 3, 576, 960) and np.array_equal(actual.view('u4'), expected.view('u4'))
    return {'ifnet_onnx_bytes': part.stat().st_size, 'ifnet_onnx_sha256': split.sha(part),
            'ifnet_nodes_identical': len(cut.graph.node), 'ifnet_initializers_identical': len(cut.graph.initializer),
            'ifnet_cpu_intermediate_bit_identical': True, 'ort': ort.__version__, 'onnx': onnx.__version__}


def audit_negatives(extractor, tmp, fixture):
    bad = tmp / 'bad.onnx'
    bad.write_bytes(b'not-the-authenticated-model')
    for model, target in [(bad, tmp / 'not-written.onnx'), (split.MODEL, tmp / 'ifnet.onnx')]:
        rejected = subprocess.run([extractor, 'extract', model, target], capture_output=True, check=False)
        assert rejected.returncode == 1
    assert not (tmp / 'not-written.onnx').exists()
    reject_out = tmp / 'red.json'
    red = subprocess.run([sys.executable, '-B', split.COMPARE, '--oracle', fixture[1] / 'out.f32', '--baseline',
                          fixture[2], '--candidate', fixture[1] / 'negative.f16', '--out', reject_out],
                         capture_output=True, check=False)
    assert red.returncode == 1 and json.loads(reject_out.read_text())['valid'] is False
    left, right = tmp / 'left.json', tmp / 'right.json'
    layer = {'Name': '/ifnet/head', 'LayerType': 'Convolution', 'TacticValue': '0x1',
             'Inputs': [{'Datatype': 'Half', 'Dimensions': [1, 3, 576, 960], 'Format': 'Linear'}]}
    for path in (left, right):
        split.dump(path, {'Layers': [layer]})
    assert split.inspect_files(left, right)['layers'] == 1
    layer['TacticValue'] = '0x2'
    right.write_text(json.dumps({'Layers': [layer]}))
    rejects(lambda: split.inspect_files(left, right))
    layer['Name'] = '/fusionnet/conv'
    for path in (left, right):
        path.write_text(json.dumps({'Layers': [layer]}))
    rejects(lambda: split.inspect_files(left, right))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', type=Path, required=True)
    a = p.parse_args()
    fixture = split.baseline_fixture()
    split.validate_fixture(*fixture)
    extractor = a.host.resolve() / 'extract-ifnet'
    with tempfile.TemporaryDirectory(dir=a.host, prefix='audit-cpu-') as directory:
        temp = Path(directory).resolve()
        part = temp / 'ifnet.onnx'
        subprocess.run([extractor, 'extract', split.MODEL, part], check=True)
        split.attest(part, split.IFNET_SHA, split.IFNET_BYTES)
        result = audit_model(part, fixture)
        split.compare(temp, 'reference-green', fixture, fixture[2])
        audit_negatives(extractor, temp, fixture)
        print(json.dumps({**result, 'reference_guard': 'green', 'known_numerical_negative': 'rejected',
                          'source_overwrite_tactic_and_gridnet_negatives': 'rejected'}, indent=2))


if __name__ == '__main__':
    main()
