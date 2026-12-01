#!/usr/bin/env python3
"""SPAN Balanced complet 1080p, conversion CPU sans retoucher les poids source."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, numpy_helper


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / ('build/chantier-nvidia/upgrade-11.5-20261130/cert-exact-stage/stage/models/onnx/'
                 '2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx')
FRAME = ROOT / 'build/chantier-nvidia/lot0-span-release-abba/input.f16'
SOURCE_SHA = 'b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c'
FRAME_SHA = '8c8b55645d1aec50a10d960b8f278f20fe2bfbbdf3ffc3eeef58cca7c41d137f'
OPS = {'Conv', 'Relu', 'Mul', 'Unsqueeze', 'Add', 'Tanh', 'Gather', 'Concat', 'Mod', 'Reshape',
       'Slice', 'Shape', 'Sub', 'Transpose', 'Div', 'Pad', 'DepthToSpace'}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def f32_lift(model):
    graph = model.graph
    require(len(graph.input) == len(graph.output) == 1 and not graph.sparse_initializer and not model.functions,
            'contrat SPAN inattendu')
    require({n.op_type for n in graph.node} == OPS and all(not n.domain for n in graph.node), 'ops différents')
    converted = 0
    for tensor in graph.initializer:
        if tensor.data_type == TensorProto.FLOAT16:
            before = numpy_helper.to_array(tensor)
            after = before.astype(np.float32)
            require(np.array_equal(before, after.astype(np.float16)), 'valeur de poids changée')
            tensor.CopyFrom(numpy_helper.from_array(after, name=tensor.name))
            converted += 1
    for node in graph.node:
        for attr in node.attribute:
            require(attr.type not in (AttributeProto.GRAPH, AttributeProto.GRAPHS, AttributeProto.TENSORS,
                                      AttributeProto.SPARSE_TENSOR, AttributeProto.SPARSE_TENSORS), 'attribut imbriqué')
            if attr.type == AttributeProto.TENSOR:
                require(attr.t.data_type != TensorProto.FLOAT16, 'constante FP16 non traitée')
    for value in [*graph.input, *graph.output, *graph.value_info]:
        require(value.type.HasField('tensor_type'), 'valeur non tensorielle')
        if value.type.tensor_type.elem_type == TensorProto.FLOAT16:
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    for value, dims in ((graph.input[0], (1, 3, 1080, 1920)), (graph.output[0], (1, 3, 2160, 3840))):
        shape = value.type.tensor_type.shape
        shape.ClearField('dim')
        for size in dims:
            shape.dim.add().dim_value = size
    model = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True, data_prop=True)
    onnx.checker.check_model(model)
    return model, converted


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scratch', type=Path, required=True)
    p.add_argument('--oracle', action='store_true')
    a = p.parse_args()
    scratch = a.scratch.resolve()
    require(scratch.parent == Path('/dev/shm') and scratch.name.startswith('kirari-portable-span-ncnn-') and
            scratch.is_dir(), 'scratch privé RAM nécessaire')
    require(sha(SOURCE) == SOURCE_SHA and sha(FRAME) == FRAME_SHA, 'source/image différente')
    target = scratch / 'span.f32.onnx'
    require(not target.exists(), 'modèle dérivé déjà présent')
    model, count = f32_lift(onnx.load(SOURCE))
    onnx.save(model, target)
    proof = {'source_sha256': SOURCE_SHA, 'image_sha256': FRAME_SHA, 'lifted_sha256': sha(target),
             'initializer_fp16_to_fp32': count, 'nodes': len(model.graph.node), 'shape': [1, 3, 1080, 1920],
             'output_shape': [1, 3, 2160, 3840]}
    if a.oracle:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        session = ort.InferenceSession(str(target), sess_options=opts, providers=['CPUExecutionProvider'])
        frame = np.fromfile(FRAME, dtype='<f2').reshape(1, 3, 1080, 1920).astype(np.float32)
        output = session.run(None, {session.get_inputs()[0].name: frame})[0]
        require(output.shape == (1, 3, 2160, 3840) and output.dtype == np.float32 and np.isfinite(output).all(),
                'oracle SPAN invalide')
        output.astype('<f4', copy=False).tofile(scratch / 'oracle.f32')
        proof['oracle_sha256'] = sha(scratch / 'oracle.f32')
        proof['onnxruntime'] = ort.__version__
        proof['oracle_scope'] = 'CPU FP32, poids relevés exactement FP16, image réelle archivée'
    (scratch / 'prepare.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    main()
