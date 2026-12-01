#!/usr/bin/env python3
"""Décompose l'écart IFNet / frontière FP16 / GridNet. Aucun chrono.

Les données GPU restent exclusivement dans le scratch RAM explicitement choisi.
Le résultat rouge antérieur n'est ni écrasé ni assimilé à un nouveau build.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import zlib

import numpy as np
import onnx
import onnxruntime as ort

import calibrate
from generate_oracle import fixture, NAMES

split = calibrate.split
HERE = calibrate.HERE
MID = split.MID
MID_SHAPE = (1, 3, 576, 960)


def models():
    split.attest(split.MODEL, split.MODEL_SHA)
    sys.path.insert(0, str(split.ROOT / 'tools/bench/qualite'))
    from fp32 import promote
    full = promote(onnx.load(split.MODEL))
    if not any(v.name == MID for v in full.graph.value_info):
        full.graph.value_info.append(onnx.helper.make_tensor_value_info(MID, onnx.TensorProto.FLOAT, MID_SHAPE))
    extractor = onnx.utils.Extractor(full)
    ifnet = extractor.extract_model(['half0', 'half1', 'time'], [MID])
    grid = extractor.extract_model([MID, *NAMES[3:]], [full.graph.output[0].name])
    for model in (ifnet, grid):
        onnx.checker.check_model(model)
    return ifnet, grid


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=['CPUExecutionProvider'])


def feeds(names):
    return {name: fixture(split.SHAPES[name], NAMES.index(name)).astype(np.float32) for name in names}


def metrics(ref, data):
    assert ref.shape == data.shape and ref.ndim == 4 and ref.shape[0:2] == (1, 3)
    pred = data.astype(np.float32, copy=False)
    delta = pred - ref
    error = np.abs(delta)
    assert np.isfinite(error).all()
    _, c, y, x = np.unravel_index(error.argmax(), error.shape)
    patch = (0, c, slice(max(0, y - 2), min(ref.shape[2], y + 3)),
             slice(max(0, x - 2), min(ref.shape[3], x + 3)))
    return {'psnr_db': [float(-10 * np.log10(np.mean(plane * plane, dtype=np.float64))) for plane in error[0]],
            'max_abs': float(error.max()), 'p99_abs': float(np.quantile(error, .99)),
            'coord_cyx': [int(c), int(y), int(x)], 'ref_at_peak': float(ref[0, c, y, x]),
            'candidate_at_peak': float(pred[0, c, y, x]),
            'ref_patch': ref[patch].tolist(), 'candidate_patch': pred[patch].tolist(),
            'signed_error_patch': delta[patch].tolist()}


def read(path, dtype, shape):
    data = np.fromfile(path, dtype=dtype).reshape(shape)
    assert np.isfinite(data).all()
    return data


def prepare(out):
    split.require(out.resolve().parent == HERE and not out.exists(), 'sortie CPU neuve attendue')
    out.mkdir()
    ifnet, grid = models()
    s = session(ifnet)
    middle, = s.run(None, feeds(NAMES[:3]))
    split.require(middle.shape == MID_SHAPE and middle.dtype == np.float32 and np.isfinite(middle).all(),
                  'oracle IFNet inattendu')
    middle.tofile(out / 'ifnet-oracle.f32')
    rounded = middle.astype('<f2')
    rounded.tofile(out / 'ifnet-oracle.f16')
    g = session(grid)
    inputs = feeds(NAMES[3:])
    complete, = g.run(None, {**inputs, MID: middle})
    half, = g.run(None, {**inputs, MID: rounded.astype(np.float32)})
    split.attest(calibrate.ORACLE / 'oracle.deflate', calibrate.COMPRESSED_SHA, 5824371)
    raw = zlib.decompress((calibrate.ORACLE / 'oracle.deflate').read_bytes(), -15)
    ref = np.frombuffer(raw, dtype='<f4').reshape(split.OUT_SHAPE)
    complete.tofile(out / 'grid-oracle-fp32-middle.f32')
    half.tofile(out / 'grid-oracle-fp16-middle.f32')
    split.dump(out / 'receipt.json', {'model_sha256': split.MODEL_SHA, 'oracle_sha256': calibrate.ORACLE_SHA,
        'providers': s.get_providers(), 'grid_providers': g.get_providers(),
        'cut_vs_full': metrics(ref, complete), 'boundary_fp16': metrics(complete, half),
        'files': {p.name: split.sha(p) for p in out.glob('*.f*')}})


def validate_cpu(path):
    proof = json.loads((path / 'receipt.json').read_text())
    split.require(proof['model_sha256'] == split.MODEL_SHA and proof['oracle_sha256'] == calibrate.ORACLE_SHA and
                  proof['providers'] == ['CPUExecutionProvider'] and proof['grid_providers'] == ['CPUExecutionProvider'],
                  'référence CPU non authentifiée')
    for name, sha in proof['files'].items():
        split.attest(path / name, sha)


def gpu(out, host, cpu, scratch):
    split.require(out.resolve().parent == HERE and not out.exists() and scratch.parent == Path('/dev/shm') and
                  scratch.name.startswith('kirari-gmfss-localize-') and not scratch.exists(), 'scratch neuf requis')
    split.require(shutil.disk_usage('/dev/shm').free >= 1024 * split.MIB, 'scratch RAM insuffisant')
    validate_cpu(cpu)
    with split.gpu_lock(quiet=False):
        counters = split.require_graphics_diagnostic()
        out.mkdir()
        split.dump(out / 'graphics.json', counters)
        scratch.mkdir()
        split.dump(out / 'scratch.json', {'path': str(scratch), 'scope': 'garder jusqu’au verdict CPU'})
        inputs, _ = calibrate.emit(scratch / 'fixture')
        ifnet, plan = scratch / 'ifnet.onnx', scratch / 'ifnet.engine'
        split.run(out, 'extract', [host / 'extract-ifnet', 'extract', split.MODEL, ifnet])
        split.attest(ifnet, split.IFNET_SHA, split.IFNET_BYTES)
        layers = out / 'ifnet-builder.layers.json'
        split.run(out, 'cold', split.ifnet_builder_args(ifnet, plan, layers), seconds=240, exact_runtime=True,
                  max_mib=192)
        identities = split.runtime_identity()
        split.dump(out / 'identity.json', {'runtime': {str(p): d for p, d in identities.items()},
            'plan_sha256': split.sha(plan), 'plan_bytes': plan.stat().st_size, 'probe_sha256': split.sha(host / 'run-split')})
        output, middle = scratch / 'candidate.f16', scratch / 'candidate-middle.f16'
        inspected = out / 'candidate.layers.json'
        split.run(out, 'infer', [host / 'run-split', 'infer', split.MODEL, plan, inputs, output, inspected, middle],
                  seconds=90, exact_runtime=True)
        split.dump(out / 'candidate-inspector.json', split.inspect_files(layers, inspected))
        oracle_native = scratch / 'native-oracle-middle.f16'
        split.run(out, 'grid-oracle', [host / 'run-split', 'grid', split.MODEL, inputs, cpu / 'ifnet-oracle.f16',
                                       oracle_native], seconds=90, exact_runtime=True)
        repeated = scratch / 'native-candidate-middle.f16'
        split.run(out, 'grid-candidate', [host / 'run-split', 'grid', split.MODEL, inputs, middle, repeated],
                  seconds=90, exact_runtime=True)
        split.dump(out / 'outputs.json', {p.name: split.sha(p) for p in (output, middle, oracle_native, repeated)})


def analyze(out, cpu, scratch, gpu_receipt):
    split.require(out.resolve().parent == HERE and not out.exists(), 'sortie analyse neuve attendue')
    validate_cpu(cpu)
    proof = json.loads((gpu_receipt / 'outputs.json').read_text())
    for name, sha in proof.items():
        split.attest(scratch / name, sha)
    mid_oracle = read(cpu / 'ifnet-oracle.f32', '<f4', MID_SHAPE)
    mid_candidate = read(scratch / 'candidate-middle.f16', '<f2', MID_SHAPE)
    complete = read(cpu / 'grid-oracle-fp32-middle.f32', '<f4', split.OUT_SHAPE)
    rounded = read(cpu / 'grid-oracle-fp16-middle.f32', '<f4', split.OUT_SHAPE)
    _, grid = models()
    expected, = session(grid).run(None, {**feeds(NAMES[3:]), MID: mid_candidate.astype(np.float32)})
    native = read(scratch / 'candidate.f16', '<f2', split.OUT_SHAPE)
    oracle_native = read(scratch / 'native-oracle-middle.f16', '<f2', split.OUT_SHAPE)
    repeated = read(scratch / 'native-candidate-middle.f16', '<f2', split.OUT_SHAPE)
    raw = zlib.decompress((calibrate.ORACLE / 'oracle.deflate').read_bytes(), -15)
    full_ref = np.frombuffer(raw, dtype='<f4').reshape(split.OUT_SHAPE)
    result = {'ifnet_trt_vs_ort': metrics(mid_oracle, mid_candidate),
              'cut_cpu_vs_full': metrics(full_ref, complete),
              'boundary_rounding_only': metrics(complete, rounded),
              'ifnet_effect_on_cpu_grid': metrics(rounded, expected),
              'native_grid_with_oracle_middle': metrics(rounded, oracle_native),
              'native_grid_with_trt_middle': metrics(expected, native),
              'repeat_grid_same_middle': metrics(native.astype(np.float32), repeated),
              'combined': metrics(full_ref, native),
              'plan_sha256': json.loads((gpu_receipt / 'identity.json').read_text())['plan_sha256']}
    # Décomposition signée au même pixel du maximum final, pas des maxima indépendants additionnés.
    c, y, x = result['combined']['coord_cyx']
    k = (0, c, y, x)
    values = [float(a[k]) for a in (full_ref, complete, rounded, expected, native)]
    result['peak_contributions'] = {'coord_cyx': [c, y, x], 'values_full_cut_rounded_trt_cpu_native': values,
        'signed_deltas_cut_boundary_ifnet_grid': [b-a for a,b in zip(values, values[1:])]}
    out.mkdir()
    expected.tofile(out / 'grid-oracle-candidate-middle.f32')
    split.dump(out / 'localization.json', result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare-cpu', type=Path)
    p.add_argument('--local-authorized', action='store_true')
    p.add_argument('--analyze-cpu', action='store_true')
    p.add_argument('--out', type=Path)
    p.add_argument('--host', type=Path)
    p.add_argument('--cpu', type=Path)
    p.add_argument('--scratch', type=Path)
    p.add_argument('--gpu-receipt', type=Path)
    a = p.parse_args()
    split.require(sum(bool(v) for v in (a.prepare_cpu, a.local_authorized, a.analyze_cpu)) == 1, 'un seul mode')
    if a.prepare_cpu:
        prepare(a.prepare_cpu)
    elif a.local_authorized:
        gpu(a.out, a.host, a.cpu, a.scratch)
    else:
        analyze(a.out, a.cpu, a.scratch, a.gpu_receipt)


if __name__ == '__main__':
    main()
