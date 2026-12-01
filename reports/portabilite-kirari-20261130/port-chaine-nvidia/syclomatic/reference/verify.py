#!/usr/bin/env python3
"""Vérifie le noyau migré sur CPU contre un oracle NumPy et les paramètres ONNX."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import onnx
from onnx import numpy_helper


root = Path(__file__).resolve().parent
repo = root.parents[4]
jobs_path = repo / 'build/chantier-nvidia/port-convolutions-fixed-v1/jobs.json'
routes_path = root.parents[1] / 'shaders-convolution-v2/receipt.json'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def coordinates(out, size, kernel, stride, dilation, pad, transpose):
    if transpose:
        sources, taps = np.nonzero(
            np.arange(size)[:, None] * stride + np.arange(kernel) * dilation - pad == out
        )
        order = np.argsort(taps)
        return sources[order], taps[order]
    taps = np.arange(kernel)
    sources = out * stride - pad + taps * dilation
    valid = (0 <= sources) & (sources < size)
    return sources[valid], taps[valid]


def oracle(parameters, weights, bias, positions, pixels):
    (batch, ci, ih, iw, co, oh, ow, kh, kw, sy, sx, dy, dx, py, px,
     groups, transpose, with_bias, round_half) = parameters
    result = []
    ci_per_group, co_per_group = ci // groups, co // groups
    for position in positions:
        n, out_channel, y, x = np.unravel_index(position, (batch, co, oh, ow))
        iy, ky = coordinates(y, ih, kh, sy, dy, py, transpose)
        ix, kx = coordinates(x, iw, kw, sx, dx, px, transpose)
        group = out_channel // co_per_group
        channels = group * ci_per_group + np.arange(ci_per_group)
        ix_in_tensor = np.ravel_multi_index(
            (n, channels[:, None, None], iy[None, :, None], ix[None, None, :]), (batch, ci, ih, iw)
        )
        if pixels is None:
            hashed = ix_in_tensor.astype(np.uint32) * np.uint32(2654435761)
            input_values = ((hashed >> 24).astype(np.int32) - 128).astype(np.float32) / np.float32(256.0)
        else:
            input_values = pixels.reshape(-1)[ix_in_tensor]
        if transpose:
            coefficient = weights[channels[:, None, None], out_channel % co_per_group,
                                  ky[None, :, None], kx[None, None, :]]
        else:
            coefficient = weights[out_channel, np.arange(ci_per_group)[:, None, None],
                                  ky[None, :, None], kx[None, None, :]]
        initial = bias[out_channel] if with_bias else np.float32(0)
        terms = np.concatenate(([initial], (input_values * coefficient).reshape(-1)))
        accumulated = np.cumsum(terms, dtype=np.float32)[-1]
        result.append(accumulated.astype(np.float16).astype(np.float32) if round_half else accumulated)
    return np.asarray(result, dtype=np.float32)


def parameters_for_job(route, job):
    p = tuple(route['push_constants'])
    n, ci, ih, iw, co, oh, ow, kh, kw, _, _, _, _, _, _, group, transpose, bias, half = p
    if list(p[:4]) != job['profile']['input'] or [n, co, oh, ow] != job['profile']['output']:
        raise ValueError(f"Formes divergentes pour {job['node']}")
    if min(n, ci, ih, iw, co, oh, ow, kh, kw, group) < 1 or ci % group or co % group:
        raise ValueError(f"Formes invalides pour {job['node']}")
    expected_weight = [ci, co // group, kh, kw] if transpose else [co, ci // group, kh, kw]
    if (expected_weight != route['weight']['shape'] or transpose != int(route['op'] == 'ConvTranspose')
            or bias != int(route['bias'] is not None) or half != int(route['output_round_half'])):
        raise ValueError(f"Métadonnées divergentes pour {job['node']}")
    return p


def job_tensors(job, route):
    path = Path(job['path'])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != job['sha256']:
        raise ValueError(f"Empreinte ONNX divergente pour {job['node']}")
    graph = onnx.load_from_string(data).graph
    node, = graph.node
    if node.op_type != route['op']:
        raise ValueError(f"Opérateur divergent pour {job['node']}")
    attributes = {'auto_pad': 'NOTSET', 'dilations': [1, 1], 'group': 1,
                  'kernel_shape': route['weight']['shape'][-2:], 'pads': [0, 0, 0, 0], 'strides': [1, 1]}
    for attr in node.attribute:
        value = onnx.helper.get_attribute_value(attr)
        attributes[attr.name] = value.decode() if isinstance(value, bytes) else value
    if attributes != route['attributes']:
        raise ValueError(f"Attributs ONNX divergents pour {job['node']}")
    for value, key in ((graph.input[0], 'input'), (graph.output[0], 'output')):
        shape = [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        if shape != job['profile'][key]:
            raise ValueError(f"Forme ONNX {key} divergente pour {job['node']}")
    output_type = graph.output[0].type.tensor_type.elem_type
    if output_type != (onnx.TensorProto.FLOAT16 if route['output_round_half'] else onnx.TensorProto.FLOAT):
        raise ValueError(f"Type ONNX de sortie divergent pour {job['node']}")
    tensors = {tensor.name: tensor for tensor in graph.initializer}
    result = []
    for name, metadata in zip(('weight', 'bias'), (route['weight'], route['bias']), strict=True):
        if metadata is None:
            result.append(np.empty(0, dtype=np.float32))
            continue
        tensor = tensors[node.input[1 if name == 'weight' else 2]]
        values = numpy_helper.to_array(tensor)
        if (list(values.shape) != metadata['shape'] or onnx.TensorProto.DataType.Name(tensor.data_type) != metadata['dtype']
                or hashlib.sha256(values.tobytes(order='C')).hexdigest() != metadata['sha256']):
            raise ValueError(f"Paramètre {name} divergent pour {job['node']}")
        result.append(values.astype(np.float32))
    return result


def spot_positions(p):
    n, _, _, _, co, oh, ow = p[:7]
    dims = (n, co, oh, ow)
    indices = [
        (0, 0, 0, 0), (0, co - 1, 0, ow - 1), (n - 1, 0, oh - 1, 0),
        (n - 1, co - 1, oh - 1, ow - 1), (n // 2, co // 2, oh // 2, ow // 2),
        (n - 1, co // 2, max(0, oh // 2 - 1), max(0, ow // 2 - 1)),
        (0, co // 2, oh // 2, max(0, ow // 2 - 1)),
        (n - 1, co // 2, max(0, oh // 2 - 1), ow // 2),
    ]
    return sorted({int(np.ravel_multi_index(index, dims)) for index in indices})


def execute(runner, parameters, weights, bias, segments, pixels=None):
    pixel_count = 0 if pixels is None else pixels.size
    runner.stdin.write(struct.pack('<23i', *parameters, weights.size, bias.size, pixel_count, len(segments)))
    for segment in segments:
        runner.stdin.write(struct.pack('<2i', *segment))
    for tensor in (weights, bias, pixels):
        if tensor is not None:
            runner.stdin.write(tensor.astype('<f4', copy=False).tobytes())
    runner.stdin.flush()
    count = sum(length for _, length in segments)
    output = runner.stdout.read(4 * count)
    if len(output) != 4 * count:
        raise RuntimeError(f"Sonde interrompue : {len(output)} octets reçus, {4 * count} attendus")
    return np.frombuffer(output, dtype='<f4')


def compare(actual, expected):
    close = actual.view(np.uint32) == expected.view(np.uint32)
    return {
        'outputs': int(expected.size),
        'nonfinite': int(np.count_nonzero(~np.isfinite(actual) | ~np.isfinite(expected))),
        'bitwise_mismatches': int(np.count_nonzero(~close)),
        'max_abs': float(np.max(np.abs(actual - expected))),
    }


def dense_cases(runner):
    profiles = {
        'conv-grouped-dilation': (2, 6, 7, 9, 9, 3, 10, 3, 3, 2, 1, 2, 1, 1, 2, 3, 0, 1, 0),
        'transpose-grouped-padding': (2, 4, 3, 4, 6, 7, 13, 3, 4, 2, 3, 1, 1, 1, 0, 2, 1, 0, 1),
    }
    rng = np.random.default_rng(20261130)
    results = {}
    for name, p in profiles.items():
        n, ci, ih, iw, co, oh, ow, kh, kw, _, _, _, _, _, _, group, transpose, with_bias, _ = p
        wshape = (ci, co // group, kh, kw) if transpose else (co, ci // group, kh, kw)
        weights = rng.uniform(-0.2, 0.2, wshape).astype(np.float32)
        pixels = rng.uniform(-0.8, 0.8, (n, ci, ih, iw)).astype(np.float32)
        bias = rng.uniform(-0.1, 0.1, co if with_bias else 0).astype(np.float32)
        count = n * co * oh * ow
        actual = execute(runner, p, weights, bias, [(0, count)], pixels)
        expected = oracle(p, weights, bias, range(count), pixels)
        results[name] = {'parameters': p, **compare(actual, expected)}
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    jobs = json.loads(jobs_path.read_text())
    routes = json.loads(routes_path.read_text())
    assert jobs['inventory_sha256'] == routes['source_inventory_sha256']
    assert jobs['shapes_sha256'] == routes['shape_profiles_sha256']
    assert jobs['pieces'].keys() == routes['routes'].keys()
    rows = list(jobs['pieces'].items())
    if args.limit is not None:
        rows = rows[:args.limit]
    suffix = '' if args.limit is None else f'-probe-{args.limit}'
    env = {**os.environ, 'ACPP_VISIBILITY_MASK': 'omp', 'ACPP_APPDB_DIR': str(root / 'appdb-cpu'),
           'OMP_NUM_THREADS': '2'}
    results, geometry = {}, set()
    with (root / f'cpu-runner{suffix}.log').open('wb') as log:
        with subprocess.Popen([root / 'cpu_runner'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=log, env=env) as runner:
            if runner.stdout.read(4) != b'CPU\n':
                raise RuntimeError('Le sélecteur CPU a échoué')
            try:
                dense = dense_cases(runner)
                for key, job in rows:
                    route = routes['routes'][key]
                    p = parameters_for_job(route, job)
                    weights, bias = job_tensors(job, route)
                    positions = spot_positions(p)
                    actual = execute(runner, p, weights, bias, [(index, 1) for index in positions])
                    expected = oracle(p, weights, bias, positions, None)
                    results[key] = {'op': route['op'], 'positions': positions, 'expected': expected.tolist(),
                                    'observed': actual.tolist(), **compare(actual, expected)}
                    geometry.add(p)
            finally:
                runner.stdin.close()
                if runner.wait() != 0:
                    raise RuntimeError(f'Sonde en échec, voir {log.name}')

    metrics = list(results.values()) + list(dense.values())
    receipt = {'jobs_sha256': sha(jobs_path), 'routes_sha256': sha(routes_path),
               'runner_sha256': sha(root / 'cpu_runner'), 'cases': len(results),
               'cpu': True, 'op_counts': Counter(x['op'] for x in results.values()),
               'distinct_geometries': len(geometry), 'sampled_outputs': sum(x['outputs'] for x in results.values()),
               'dense_outputs': sum(x['outputs'] for x in dense.values()),
               'bitwise_mismatches': sum(x['bitwise_mismatches'] for x in metrics),
               'nonfinite': sum(x['nonfinite'] for x in metrics),
               'max_abs': max(x['max_abs'] for x in metrics), 'dense_synthetic_cases': dense, 'jobs': results}
    (root / f'cpu-receipt{suffix}.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: value for key, value in receipt.items() if key != 'jobs'}, indent=2))
    if receipt['bitwise_mismatches'] or receipt['nonfinite']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
