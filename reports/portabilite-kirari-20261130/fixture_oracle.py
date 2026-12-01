"""Fixtures communes des graphes portables, contrôle CPU hors classement."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort

ort.disable_telemetry_events()

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools/bench/qualite'))
from fp32 import promote


def digest(data):
    return hashlib.sha256(data).hexdigest()


def payload(case):
    generator = np.random.Generator(np.random.PCG64(case['seed']))
    values = generator.integers(-512, 513, size=case['shape'], dtype=np.int16)
    return (values.astype('<f2') * np.float16(1 / 1024)).astype('<f2', copy=False)


def authenticate(case):
    path = ROOT / case['path']
    raw = path.read_bytes()
    if digest(raw) != case['sha256']:
        raise ValueError(f'{case["id"]} : empreinte du graphe différente')
    model = onnx.load_from_string(raw)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
        raise ValueError('poids externes non attestés')
    [input_] = model.graph.input
    shape = [dim.dim_value for dim in input_.type.tensor_type.shape.dim]
    if input_.type.tensor_type.elem_type != onnx.TensorProto.FLOAT16 or shape != case['shape']:
        raise ValueError(f'{case["id"]} : ABI entrée différente')
    return model, input_.name


def oracle(case, model, name, emit=None):
    values = payload(case)
    values32 = values.astype('<f4')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(promote(model).SerializeToString(), options, providers=['CPUExecutionProvider'])
    if session.get_providers() != ['CPUExecutionProvider']:
        raise ValueError('oracle CPU seul requis')
    outputs = session.run(None, {name: values32})
    if any(x.dtype != np.float32 or not np.isfinite(x).all() for x in outputs):
        raise ValueError('oracle hors contrat ou non fini')
    if emit is not None:
        with (emit / f'{case["id"]}.input.f16').open('xb') as stream:
            stream.write(memoryview(values).cast('B'))
    result = []
    for index, (info, out) in enumerate(zip(session.get_outputs(), outputs, strict=True)):
        arr = np.ascontiguousarray(out, dtype='<f4')
        if emit is not None:
            with (emit / f'{case["id"]}.output{index}.f32').open('xb') as stream:
                stream.write(memoryview(arr).cast('B'))
        result.append({'name': info.name, 'shape': arr.shape, 'sha256': digest(memoryview(arr).cast('B'))})
    return {'input_sha256': digest(memoryview(values).cast('B')), 'outputs_f32': result,
            'onnxruntime': ort.__version__, 'numpy': np.__version__, 'onnx': onnx.__version__}


if __name__ == '__main__':
    cases = json.loads((HERE / 'fixtures.json').read_text())['cases']
    by_id = {case['id']: case for case in cases}
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--oracle', choices=by_id, help='une seule fixture synthétique par invocation')
    cli.add_argument('--emit', type=Path, help='écrit les données uniquement sur demande explicite')
    args = cli.parse_args()
    if args.emit and (not args.oracle or not args.emit.is_dir() or any(args.emit.iterdir())):
        cli.error('--emit exige un dossier vide existant et --oracle')
    for case in [by_id[args.oracle]] if args.oracle else cases:
        model, name = authenticate(case)
        result = {'id': case['id'], 'model_sha256': case['sha256'], 'input_name': name,
                  'input_shape': case['shape'], 'status': 'graph-authenticated'}
        if args.oracle:
            result.update(oracle(case, model, name, args.emit))
            result['status'] = 'cpu-oracle-only'
        print(json.dumps(result, separators=(',', ':')))
