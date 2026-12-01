#!/usr/bin/env python3
"""Prépare un isolat du CNN et de l’application des poids de GMFlow, puis vérifie la parité."""

import argparse
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

from probe_coupled import FEATURE, FEATURE_SHAPE, FEATURE_TAP, LOGITS_CNN, make_cnn_model
from probe_level1 import (CASE, FLOW, FLOW_SHAPE, HERE, LOGITS, LOGIT_SHAPE, OUTS, ROLES, UPSAMPLE,
                          make_cut, margins, oracle, p, rgb, stats)


FIXTURE = HERE / 'isolated-tail-fixture'
BASE = p.mask.BASE / CASE / 'metrics.json'
LIMIT = 64 * 1024**2
PLAN_FILE_CAP = 256 * 1024**2
SPEC = {'cnn': ({FLOW: FLOW_SHAPE, FEATURE: FEATURE_SHAPE}, {LOGITS_CNN: LOGIT_SHAPE}),
        'apply': ({FLOW: FLOW_SHAPE, LOGITS: LOGIT_SHAPE}, dict(zip(OUTS, (p.m3.OUTPUTS[r] for r in ROLES))))}


def quality(pair, reference, truth, baseline):
    values = [pair[n] for n in OUTS]
    expected = [reference[n] for n in OUTS]
    metrics = {role: p.m3.metrics(value, wanted, role) for role, value, wanted in
               zip(ROLES, values, expected, strict=True)}
    flips = np.count_nonzero(margins(values[0][0], values[1][0])[1] != truth, axis=(1, 2)).tolist()
    eligible = max(flips) <= rgb.gpu.MAX_MASK_FLIPS and all(
        p.m3.eligible(metrics[n], baseline[n], n) for n in ROLES)
    return {'level1_metrics': metrics, 'mask_flips': flips, 'isolated_subset_eligible': eligible,
            'exact_flows': all(p.mask.arr_sha(a) == p.mask.arr_sha(b) for a, b in zip(values, expected, strict=True))}


def prepare():
    p.check(not FIXTURE.exists() and shutil.disk_usage(HERE).free > LIMIT, 'espace pour une fixture neuve')
    decision, capture = rgb.checked_capture()
    ref, flow, logits, entry, [feature] = oracle(((FEATURE_TAP, FEATURE_SHAPE),))
    outputs = {n: ref[r] for n, r in zip(OUTS, ROLES, strict=True)}
    truth = ref[p.mask.METRIC][0, 12:14].astype(np.uint8)
    baseline = p.load(BASE)
    expected_quality = quality(outputs, outputs, truth, baseline)
    mixed = quality({n: capture[r] for n, r in zip(OUTS, ROLES, strict=True)}, outputs, truth, baseline)
    p.check(expected_quality['isolated_subset_eligible'] and expected_quality['mask_flips'] == [0, 0] and
            not mixed['isolated_subset_eligible'] and max(mixed['mask_flips']) > rgb.gpu.MAX_MASK_FLIPS,
            'contrôle positif et refus des masques')

    cnn = make_cnn_model()
    cnn_session = p.mask.session(cnn.SerializeToString())
    logits_cpu, = cnn_session.run(None, {FLOW: flow, FEATURE: feature})
    p.check(p.mask.arr_sha(logits_cpu) == p.mask.arr_sha(logits), 'fixture CNN différente')
    cut_session, cut_sha = make_cut()
    apply_path = UPSAMPLE / 'upsample-cut-fp32.onnx'
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    apply_session = ort.InferenceSession(str(apply_path), opts, providers=['CPUExecutionProvider'])
    taps = cut_session.run(list(OUTS), {FLOW: flow, LOGITS: logits})
    taken = apply_session.run(None, {FLOW: flow, LOGITS: logits})
    p.check(all(p.mask.arr_sha(x) == p.mask.arr_sha(y) == p.mask.arr_sha(outputs[n])
                for n, x, y in zip(OUTS, taps, taken, strict=True)), 'fixture application différente')
    FIXTURE.mkdir()
    onnx.save(cnn, FIXTURE / 'cnn.onnx')
    shutil.copyfile(apply_path, FIXTURE / 'apply.onnx')
    arrays = {'flow.f32': flow, 'feature.f32': feature, 'logits.f32': logits, 'masks.u8': truth,
              'flow0-oracle.f32': outputs[OUTS[0]], 'flow1-oracle.f32': outputs[OUTS[1]]}
    for name, array in arrays.items():
        array.tofile(FIXTURE / name)
    files = {f.name: {'sha256': p.sha(f), 'bytes': f.stat().st_size} for f in sorted(FIXTURE.iterdir())}
    p.check(sum(v['bytes'] for v in files.values()) < LIMIT, 'budget fixture')
    p.dump(FIXTURE / 'receipt.json', {'case': CASE, 'evidence_plan_sha256': decision['plan_sha'],
                                     'mixed_model_sha256': decision['model_sha'], 'cut_sha256': cut_sha,
                                     'input_sha256': entry['input_sha256'], 'baseline_sha256': p.sha(BASE),
                                     'ort': ort.__version__, 'files': files, 'cpu_outputs_all_byte_exact': True,
                                     'cpu_control': expected_quality, 'archived_mixed_negative_guard': mixed})


def preflight():
    receipt = p.load(FIXTURE / 'receipt.json')
    p.check(receipt['cpu_outputs_all_byte_exact'] and p.sha(BASE) == receipt['baseline_sha256'] and
            p.sha(rgb.gpu.MODEL) == receipt['mixed_model_sha256'] and
            p.sha(rgb.gpu.OUT / 'model.plan') == receipt['evidence_plan_sha256'] and
            p.sha(FIXTURE / 'apply.onnx') == receipt['cut_sha256'], 'preuves amont de la fixture')
    for name, spec in receipt['files'].items():
        path = FIXTURE / name
        p.check(path.stat().st_size == spec['bytes'] and p.sha(path) == spec['sha256'], name)
    for path in (p.TRTEXEC, p.RUNTIME / 'libnvinfer.so.11'):
        p.check(p.sha(path) == p.PIN[path], 'identité TensorRT ' + str(path))
    for stage, (inputs, outputs) in SPEC.items():
        model = onnx.load(FIXTURE / f'{stage}.onnx')
        onnx.checker.check_model(model, full_check=True)
        for found, wanted in ((model.graph.input, inputs), (model.graph.output, outputs)):
            types = {v.name: (v.type.tensor_type.elem_type, tuple(d.dim_value for d in v.type.tensor_type.shape.dim))
                     for v in found}
            p.check(types == {n: (onnx.TensorProto.FLOAT, shape) for n, shape in wanted.items()}, stage)
    return receipt


def inspect(stage, path):
    document = p.load(path)
    inputs, outputs = SPEC[stage]
    expected = {name: {'mode': mode, 'shape': list(shape), 'dtype': 'Float', 'format': 'kLINEAR'}
                for mode, group in (('Input', inputs), ('Output', outputs)) for name, shape in group.items()}
    bindings = {}
    for row in document['I/O Tensors']:
        name = row['Name']
        profile, = row['ProfileInfo']
        p.check(name in expected and name not in bindings and row['Location'] == 'Device' and
                row['IsShapeInferenceIO'] is False and re.search(r'\bkLINEAR\b', profile['Format']), name)
        if name in inputs:
            p.check(all(tuple(profile[key]) == inputs[name] for key in ('MinShape', 'OptShape', 'MaxShape')), name)
        bindings[name] = {'mode': row['IOMode'], 'shape': row['Dimensions'], 'dtype': row['DataType'], 'format': 'kLINEAR'}
    p.check(bindings == expected and not any('tf32' in (v.get('TacticName') or '').lower()
                                             for v in document['Layers']), 'Inspector isolat ' + stage)
    return bindings, p.m3.inspection(document)


def raw_name(name, mode, shape):
    return p.m3.raw_filename(name, mode, shape).removesuffix('.fp16.raw') + '.fp32.raw'


def infer(stage, engine_folder, execution_folder, bindings, inspection):
    execution_folder.mkdir()
    input_arg = ','.join(f'{name}:{path}' for name, path in bindings.items())
    command = [str(p.TRTEXEC), f'--loadEngine={engine_folder / "model.plan"}', f'--loadInputs={input_arg}',
               '--warmUp=0', '--duration=0', '--iterations=1', '--dumpRawBindingsToFile',
               f'--exportLayerInfo={execution_folder / "layers.json"}']
    rgb.gpu.run(command, execution_folder, 'infer', 60)
    p.check(inspect(stage, execution_folder / 'layers.json') == inspection, 'Inspector au rejeu ' + stage)
    inputs, outputs = SPEC[stage]
    for name, shape in inputs.items():
        raw = execution_folder / raw_name(name, 'input', shape)
        p.check(p.sha(raw) == p.sha(bindings[name]), 'entrée effective ' + name)
        raw.unlink()
    result = {}
    for name, shape in outputs.items():
        path = execution_folder / raw_name(name, 'output', shape)
        p.check(path.stat().st_size == 4 * math.prod(shape), 'taille ' + name)
        result[name] = rgb.load_array(path, '<f4', shape)
    return result


def execute(out, receipt, *, reserve):
    p.check(not out.exists() and shutil.disk_usage(out.parent).free > reserve + PLAN_FILE_CAP + LIMIT,
            'espace de sortie insuffisant pour les isolats')
    flow = FIXTURE / 'flow.f32'
    logits = FIXTURE / 'logits.f32'
    with p.split.gpu_lock(quiet=False):
        out.mkdir()
        p.graphics_preflight(out)
        stages = {}
        plans = {}
        for stage in SPEC:
            folder = out / stage
            folder.mkdir()
            command = [str(p.TRTEXEC), f'--onnx={FIXTURE / (stage + ".onnx")}', '--builderOptimizationLevel=5',
                       '--tilingOptimizationLevel=3', '--inputIOFormats=chw', '--outputIOFormats=chw',
                       '--profilingVerbosity=detailed', '--noTF32', '--skipInference',
                       f'--saveEngine={folder / "model.plan"}', f'--exportLayerInfo={folder / "layers.json"}']
            rgb.gpu.run(command, folder, 'build', 120, file_cap=PLAN_FILE_CAP)
            stages[stage] = (folder, inspect(stage, folder / 'layers.json'))
            plans[stage] = p.sha(folder / 'model.plan')
        cnn_dir = out / 'cnn-oracle-inputs'
        cnn, cnn_inspection = stages['cnn']
        apply, apply_inspection = stages['apply']
        got_logits = infer('cnn', cnn, cnn_dir, {FLOW: flow, FEATURE: FIXTURE / 'feature.f32'},
                           cnn_inspection)[LOGITS_CNN]
        trt_path = cnn_dir / raw_name(LOGITS_CNN, 'output', LOGIT_SHAPE)
        direct = infer('apply', apply, out / 'apply-oracle-logits', {FLOW: flow, LOGITS: logits}, apply_inspection)
        combined = infer('apply', apply, out / 'apply-trt-logits', {FLOW: flow, LOGITS: trt_path}, apply_inspection)
        p.check(all(p.sha(folder / 'model.plan') == plans[stage] for stage, (folder, _) in stages.items()),
                'plans identiques après les trois relectures')

    cut, _ = make_cut()
    from_cnn = dict(zip(OUTS, cut.run(list(OUTS), {FLOW: rgb.load_array(flow, '<f4', FLOW_SHAPE),
                                                       LOGITS: got_logits}), strict=True))
    reference = {name: rgb.load_array(FIXTURE / f'flow{i}-oracle.f32', '<f4', p.m3.OUTPUTS[role])
                 for i, (name, role) in enumerate(zip(OUTS, ROLES, strict=True))}
    truth = np.fromfile(FIXTURE / 'masks.u8', 'u1').reshape(2, 576, 960)
    baseline = p.load(BASE)
    arms = {name: quality(pair, reference, truth, baseline) for name, pair in
            [('cnn_trt_apply_cpu', from_cnn), ('cnn_cpu_apply_trt', direct), ('cnn_trt_apply_trt', combined)]}
    p.dump(out / 'decision.json', {'scope': 'Isolats à entrées communes. Aucune identité des taps du plan entier.',
                                   'fixture_sha256': p.sha(FIXTURE / 'receipt.json'), 'case': receipt['case'],
                                   'plans': plans,
                                   'byte_exact_effective_inputs': True,
                                   'output_sha256': {'cnn': p.mask.arr_sha(got_logits),
                                                     'apply_oracle_logits': {n: p.mask.arr_sha(x) for n, x in direct.items()},
                                                     'apply_trt_logits': {n: p.mask.arr_sha(x) for n, x in combined.items()}},
                                   'logits_error': stats(got_logits.astype(np.float64) -
                                                         rgb.load_array(logits, '<f4', LOGIT_SHAPE)), 'arms': arms})
    return all(row['isolated_subset_eligible'] for row in arms.values())


def execute_temporary(out, receipt):
    temporary_root = Path('/tmp')
    p.check(temporary_root.stat().st_dev != HERE.stat().st_dev, 'isoler les données brutes du disque de travail')
    with tempfile.TemporaryDirectory(prefix='kirari-gmflow-level1-', dir=temporary_root) as directory:
        scratch = Path(directory) / 'capture'
        try:
            return execute(scratch, receipt, reserve=LIMIT)
        finally:
            if scratch.exists():
                kept = [file for file in scratch.rglob('*') if file.is_file() and
                        (file.suffix in ('.json', '.log') or file.name.startswith('loader.') or
                         (file.suffix == '.plan' and (file.parent / 'layers.json').is_file()))]
                size = sum(file.stat().st_size for file in kept)
                p.check(shutil.disk_usage(out.parent).free > size + LIMIT, 'espace de conservation des preuves')
                out.mkdir()
                for file in kept:
                    destination = out / file.relative_to(scratch)
                    destination.parent.mkdir(exist_ok=True, parents=True)
                    shutil.copy2(file, destination)


def replay_cnn(engine, out, receipt):
    p.check(engine.is_relative_to(HERE) and out.parent == HERE and not out.exists(), 'isolat CNN local')
    inspection = inspect('cnn', engine / 'layers.json')
    plan_sha = p.sha(engine / 'model.plan')
    with p.split.gpu_lock(quiet=False):
        out.mkdir()
        p.graphics_preflight(out)
        path = FIXTURE / 'flow.f32'
        got = infer('cnn', engine, out / 'cnn-oracle-inputs', {FLOW: path, FEATURE: FIXTURE / 'feature.f32'},
                    inspection)[LOGITS_CNN]
        p.check(p.sha(engine / 'model.plan') == plan_sha, 'plan CNN modifié')

    logits = rgb.load_array(FIXTURE / 'logits.f32', '<f4', LOGIT_SHAPE)
    cut, _ = make_cut()
    flows = rgb.load_array(path, '<f4', FLOW_SHAPE)
    candidate = dict(zip(OUTS, cut.run(list(OUTS), {FLOW: flows, LOGITS: got}), strict=True))
    reference = {name: rgb.load_array(FIXTURE / f'flow{i}-oracle.f32', '<f4', p.m3.OUTPUTS[role])
                 for i, (name, role) in enumerate(zip(OUTS, ROLES, strict=True))}
    truth = np.fromfile(FIXTURE / 'masks.u8', 'u1').reshape(2, 576, 960)
    comparison = quality(candidate, reference, truth, p.load(BASE))
    p.dump(out / 'decision.json', {'scope': 'CNN TensorRT, pondération ORT fixe, entrées communes',
                                   'case': receipt['case'], 'fixture_sha256': p.sha(FIXTURE / 'receipt.json'),
                                   'plan_sha256': plan_sha, 'effective_inputs_byte_exact': True,
                                   'logits_sha256': p.mask.arr_sha(got),
                                   'logits_error': stats(got.astype(np.float64) - logits), 'arm': comparison})
    return comparison['isolated_subset_eligible']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--execute-local-authorized', type=Path, metavar='NEW_FOLDER')
    mode.add_argument('--execute-temporary-authorized', type=Path, metavar='NEW_FOLDER')
    mode.add_argument('--replay-cnn-authorized', type=Path, nargs=2, metavar=('ENGINE_DIR', 'NEW_FOLDER'))
    args = parser.parse_args()
    if args.prepare:
        p.check(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and ort.__version__ == '1.31.0', 'CPU/ORT 1.31')
        prepare()
    receipt = preflight()
    print('Fixture, contrats FP32 et identités hôte PASS.', flush=True)
    if args.replay_cnn_authorized:
        engine, out = (path.resolve() for path in args.replay_cnn_authorized)
        raise SystemExit(not replay_cnn(engine, out, receipt))
    destination = args.execute_local_authorized or args.execute_temporary_authorized
    if destination:
        out = destination.resolve()
        p.check(out.parent == HERE and not out.exists(), 'sortie de preuve neuve et locale')
        if args.execute_temporary_authorized:
            raise SystemExit(not execute_temporary(out, receipt))
        raise SystemExit(not execute(out, receipt, reserve=p.m3.MIN_FREE))


if __name__ == '__main__':
    main()
