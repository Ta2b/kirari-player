#!/usr/bin/env python3
"""Capture SPAN Slang et compare l'image entière au témoin et à l'oracle CPU FP32."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import quality as shared
import prepare as prep

HERE = Path(__file__).resolve().parent
SPAN = shared.BASE / 'span-private'
RETUNE = SPAN / 'retune4x8-private'
TAG = '[.span_slang_quality]'
SHAPE = (3, 2160, 3840)


def prepare(out, module):
    arm = shared.load(module / 'arm.json')
    catalog = shared.load(module / 'catalog.json')
    parent = shared.load(SPAN / 'prepare-v1.json')
    original = shared.load(RETUNE / 'prepare-v1.json')
    control = shared.load(RETUNE / 'quality/result.json')
    artifact, = [name for name in catalog if name.startswith('2x_AnimeJaNai')]
    fixed = Path(parent['fixed_span_input'])
    previous = Path(original['candidate_plan']).parent / 'captures/span-fixed.f16'
    prep.player.need(prep.sha(Path(arm['module'])) == arm['module_sha256'] and control['fixed_span_gate'] and
                     prep.sha(fixed) == parent['fixed_span_input_sha256'] and
                     prep.sha(previous) == control['raw_sha256']['span-fixed.f16'], 'identité SPAN fixe différente')
    out.mkdir(parents=True, exist_ok=False)
    plan, = [row['path'] for key, row in catalog.items() if key == artifact]
    shared.clone(Path(plan), out / artifact)
    shared.clone(fixed, out / 'input.f16')
    helper_source = (shared.RIFE / 'stage_probe.inc').read_text()
    helpers = out / 'helpers.inc'
    helpers.write_text(helper_source[:helper_source.index('namespace kirari::gpu::vk {')] +
        helper_source[helper_source.index('namespace kirari::gpu::vk::test {'):helper_source.index('TEST_CASE("Diagnostic étage')] +
        '} // namespace kirari::gpu::vk::test\n')
    tests = prep.SRC.parent / 'tests/unit/vk_backend'
    wrapper = out / 'span.cpp'
    wrapper.write_text(f'#include "{tests / "rife_fused_chain_test.cpp"}"\n#include "{helpers}"\n'
        f'#define KIRARI_SLANG_QUALITY_PATH "{out}"\n#define KIRARI_SLANG_QUALITY_ARTIFACT "{out / artifact}"\n'
        f'#include "{HERE / "span_quality.inc"}"\n')
    obj = out / 'span.o'
    prep.player.call([*original['compile'][:-4], '-c', wrapper, '-o', obj], out / 'compile.log', 120)
    binary = out / 'span-slang-quality'
    archive, = [arg for arg in prep.MOTION['commands']['link'] if arg.endswith('libkirari_vk_backend.a')]
    prep.player.need(prep.sha(Path(archive)) == prep.MOTION['archive']['private_sha256'], 'archive B2 différente')
    args = [str(obj) if arg.endswith('/rife_fused_chain_test.cpp.o') else str(binary) if arg == original['binary']
            else archive if arg.endswith('libkirari_vk_backend.a') else arg for arg in original['link']]
    args[args.index(archive):args.index(archive)] = [str(module / f'{unit}.o') for unit in
        ('net_engine', 'pipeline', 'vulkan_backend', 'rife_fused_engine')]
    prep.player.call(args, out / 'link.log', 120)
    prep.player.call([binary, TAG, '--list-tests'], out / 'list.log', 30)
    shared.dump(out / 'prepared.json', dict(binary=str(binary), binary_sha256=prep.sha(binary),
        control=str(previous), control_sha256=prep.sha(previous), artifact=artifact, artifact_sha256=prep.sha(out/artifact),
        model=parent['source_span'], model_sha256=parent['source_span_sha256'], input_sha256=prep.sha(fixed),
        oracle_sha256=parent['fixed_span_oracle_sha256'], module_sha256=arm['module_sha256'], gpu_accessed=False))
    print(f'CPU PASS : {binary}')


def metrics(out, ref):
    prep.player.need(out.shape == ref.shape == SHAPE and np.isfinite(out).all() and np.isfinite(ref).all(), 'sortie SPAN non finie')
    delta = np.abs(out.astype(np.float64) - ref)
    rms = np.sqrt(np.mean(delta ** 2, axis=(1, 2)))
    return dict(max_abs=float(delta.max()), p99_abs=float(np.quantile(delta, .99)),
                psnr_db=[float(-20 * np.log10(x)) if x else None for x in rms])


def compare(out, oracle):
    prepared = shared.load(out / 'prepared.json')
    reference = Path(prepared['control'])
    candidate = out / 'span-fixed.f16'
    prep.player.need(prep.sha(reference) == prepared['control_sha256'], 'témoin SPAN différent')
    ref = np.memmap(reference, dtype='<f2', mode='r', shape=SHAPE)
    result = np.memmap(candidate, dtype='<f2', mode='r', shape=SHAPE)
    exact = prep.sha(candidate) == prepared['control_sha256']
    previous = shared.load(RETUNE / 'quality/result.json')['fixed_span_metrics']
    evidence = dict(bitexact_to_qualified_control=exact,
                    control_sha256=prepared['control_sha256'], candidate_sha256=prep.sha(candidate),
                    against_control=metrics(result, ref), historical_gate=True if exact else None)
    if exact:
        evidence['against_ort_cpu_from_exact_control'] = previous
    if oracle and not exact:
        sys.path.insert(0, str(HERE.parents[1]))
        from span_full_ncnn_prepare import f32_lift
        import onnx
        import onnxruntime as ort

        model = Path(prepared['model'])
        prep.player.need(prep.sha(model) == prepared['model_sha256'], 'poids source SPAN modifiés')
        lifted, _ = f32_lift(onnx.load(model))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        session = ort.InferenceSession(lifted.SerializeToString(), sess_options=opts, providers=['CPUExecutionProvider'])
        frame = np.fromfile(out / 'input.f16', dtype='<f2').reshape(1, 3, 1080, 1920).astype(np.float32)
        truth = session.run(None, {session.get_inputs()[0].name: frame})[0].reshape(SHAPE)
        digest = hashlib.sha256(truth.astype('<f4', copy=False).tobytes()).hexdigest()
        prep.player.need(digest == prepared['oracle_sha256'], 'oracle ORT reconstruit différent')
        evidence['against_ort_cpu'] = score = metrics(result, truth)
        evidence['historical_gate'] = (score['max_abs'] <= 1.1 * previous['max_abs'] and
            score['p99_abs'] <= 1.1 * previous['p99_abs'] and all(a is None or a >= max(55, b - .25) for a, b in
                zip(score['psnr_db'], previous['psnr_db'], strict=True)))
        evidence['ort_version'] = ort.__version__
        evidence['ort_sha256'] = digest
    shared.dump(out / 'comparison.json', evidence)
    print(json.dumps(evidence))


def run(out):
    prepared = shared.load(out / 'prepared.json')
    binary = Path(prepared['binary'])
    artifact = out / prepared['artifact']
    prep.player.need(prep.sha(binary) == prepared['binary_sha256'] and
        prep.sha(out / 'input.f16') == prepared['input_sha256'] and prep.sha(artifact) == prepared['artifact_sha256'] and
        not (out / 'capture.log').exists(), 'prévol SPAN différent')
    locks = (Path('/run/user/1000/kirari-banc-zml-1000.lock'), prep.ROOT / 'build/chantier-nvidia/rtx.lock')
    icd = '/usr/share/vulkan/icd.d/nvidia_icd.json'
    env = {**os.environ, 'VK_ICD_FILENAMES': icd, 'VK_DRIVER_FILES': icd}
    with locks[0].open('rb') as primary, locks[1].open('rb') as secondary:
        for lock in (primary, secondary):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (out / 'capture.log').open('wb') as log:
            subprocess.run([binary, TAG], check=True, timeout=90, env=env, stdout=log, stderr=subprocess.STDOUT)
    prep.player.need(prep.MARKER in (out / 'capture.log').read_text(), 'route Slang SPAN absente')
    compare(out, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'run', 'compare'))
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--module', type=Path)
    parser.add_argument('--oracle', action='store_true')
    args = parser.parse_args()
    if args.mode == 'prepare':
        prep.player.need(args.module is not None, 'dossier du module Slang requis')
        prepare(args.work.resolve(), args.module.resolve())
    elif args.mode == 'run':
        run(args.work.resolve())
    else:
        compare(args.work.resolve(), args.oracle)
