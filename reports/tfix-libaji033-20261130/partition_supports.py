"""Dérivation indépendante des six appuis TFix : microbanc batch 1/2/3/6.

Ne change ni les poids ni le calcul d'un appui. Aucune construction TRT/GPU ici.
Seuls B2 et la tête existants, dont les opérateurs sont locaux à chaque appui.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/bench/qualite'))
import fp32  # noqa: E402

ALLOWED = {'Conv', 'LeakyRelu', 'Mul', 'Add'}
SIZES = (6, 3, 2, 1)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_local(graph):
    """Refuse tout opérateur ou constante capable de mélanger les appuis."""
    assert len(graph.input) == 1 and len(graph.output) == 1
    assert not graph.sparse_initializer and not graph.value_info
    initializers = {v.name: v for v in graph.initializer}
    values = {graph.input[0].name}
    for node in graph.node:
        assert node.op_type in ALLOWED and node.domain in ('', 'ai.onnx')
        assert len(node.output) == 1 and node.input[0] in values
        if node.op_type == 'Conv':
            assert len(node.input) in (2, 3) and all(x in initializers for x in node.input[1:])
            assert len(initializers[node.input[1]].dims) == 4
            if len(node.input) == 3:
                assert len(initializers[node.input[2]].dims) == 1
        elif node.op_type == 'LeakyRelu':
            assert len(node.input) == 1
        else:
            assert len(node.input) == 2
            rhs = node.input[1]
            if rhs in initializers:
                dims = tuple(initializers[rhs].dims)
                assert len(dims) <= 4 and (len(dims) < 4 or dims[0] == 1)
            else:
                assert rhs in values
        values.add(node.output[0])
    assert graph.output[0].name in values


def derive(path, n):
    model = onnx.load(path, load_external_data=False)
    check_local(model.graph)
    assert n in SIZES
    dims = model.graph.input[0].type.tensor_type.shape.dim
    assert len(dims) == 4 and dims[0].dim_value == 6 and all(d.dim_value > 0 for d in dims)
    # Les graphes d'origine ont une sortie sans forme; l'inférence l'explicite pour le builder.
    dims[0].dim_value = n
    if model.graph.output[0].type.tensor_type.HasField('shape'):
        model.graph.output[0].type.tensor_type.ClearField('shape')
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    shape = [d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim]
    assert len(shape) == 4 and shape[0] == n and all(d > 0 for d in shape)
    return model, shape


def ort_session(model):
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    # Pas d'algorithme d'optimisation différent entre batch/partitions pour l'oracle.
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(fp32.promote(model).SerializeToString(), opt,
                                   providers=['CPUExecutionProvider'])
    assert session.get_providers() == ['CPUExecutionProvider']
    return session


def oracle(model_paths, source, shape):
    data = np.fromfile(source, dtype='<f2').reshape(shape).astype(np.float32)
    assert np.isfinite(data).all()
    reference_session = ort_session(onnx.load(model_paths[6]))
    name = reference_session.get_inputs()[0].name
    reference = reference_session.run(None, {name: data})[0]
    assert reference.shape[0] == 6 and np.isfinite(reference).all()
    results = {}
    for n in (3, 2, 1):
        sess = ort_session(onnx.load(model_paths[n]))
        got = np.concatenate([sess.run(None, {name: data[i:i+n]})[0]
                              for i in range(0, 6, n)], axis=0)
        assert got.shape == reference.shape and np.isfinite(got).all()
        delta = np.abs(got.astype(np.float64) - reference)
        # Les opérateurs sont séparables par appui. On exige identité FP32 de l'oracle CPU.
        unequal = int(np.count_nonzero(got.view(np.uint32) != reference.view(np.uint32)))
        results[str(n)] = {'unequal_fp32_words': unequal, 'max_abs': float(delta.max()),
                           'shape': list(got.shape)}
        assert unequal == 0, (n, results[str(n)])
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--oracle', action='store_true', help='exécuter ORT CPU après la dérivation')
    args = ap.parse_args()
    assert not args.out.exists(), 'dossier neuf exigé'
    manifest = json.loads(args.manifest.read_text())
    assert {x['role'] for x in manifest['pieces'].values()} == {'bloc2', 'conf'}
    args.out.mkdir(parents=True)
    proof = {'source_manifest_sha256': sha(args.manifest), 'pieces': {}}
    for name, entry in manifest['pieces'].items():
        source = Path(entry['piece'])
        assert sha(source) == entry['piece_sha256']
        role = entry['role']
        record = {'source': str(source), 'source_sha256': sha(source), 'batches': {}}
        paths = {}
        for n in SIZES:
            model, output_shape = derive(source, n)
            target = args.out / f'{role}-batch{n}.onnx'
            onnx.save_model(model, target)
            paths[n] = target
            record['batches'][str(n)] = {'sha256': sha(target), 'output_shape': output_shape}
        if args.oracle:
            captured = manifest['windows'][0]
            selected = next(x for x in captured['inputs'] if x['name'] == name)
            data = args.manifest.parent / selected['input']
            assert sha(data) == selected['input_sha256']
            record['oracle'] = oracle(paths, data, selected['shape'])
            record['input_sha256'] = sha(data)
        proof['pieces'][role] = record
    (args.out / 'proof.json').write_text(json.dumps(proof, indent=2) + '\n')
    print('B2 et tête : 4 partitions dérivées chacune ;', 'oracle CPU effectué' if args.oracle else 'oracle restant')


if __name__ == '__main__':
    main()
