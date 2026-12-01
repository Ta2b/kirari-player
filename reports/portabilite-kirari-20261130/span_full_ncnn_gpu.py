#!/usr/bin/env python3
"""Qualification NCNN du SPAN entier ; GPU réservé, aucun repli CPU."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from span_full_ncnn_cpu_qualify import HERE, metrics
from span_full_ncnn_prepare import ROOT, FRAME, FRAME_SHA, SOURCE_SHA, require, sha
from probe import run_ncnn_vulkan


RUNNER_RECEIPT = HERE / 'span-full-ncnn-runner-20261130.json'
STOCK = ROOT / 'build/chantier-nvidia/lot0-span-release-abba/native.f32'
STOCK_SHA = 'cc34d3da068775f7afe4f9c6fc097a2d2d8902d163fb39b80e442de6a6a2c942'


def array_sha(array):
    return hashlib.sha256(array.astype('<f4', copy=False).tobytes()).hexdigest()


def gate(precision, candidate, baseline):
    if precision == 'fp32':
        return candidate['max_abs'] <= 1e-4 and all(x >= 80 for x in candidate['psnr_db'])
    return (candidate['max_abs'] <= 1.1 * baseline['max_abs'] and
            candidate['p99_abs'] <= 1.1 * baseline['p99_abs'] and
            all(a >= max(55, b - .25) for a, b in zip(candidate['psnr_db'], baseline['psnr_db'])))


def dump(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2)
        f.write('\n')


def run(scratch, out, routes):
    cpu = json.loads((HERE / 'span-full-ncnn-cpu-20261130.json').read_text())
    proof = cpu['source']
    runner_proof = json.loads(RUNNER_RECEIPT.read_text())
    runner = Path(runner_proof['binary'])
    require(runner.is_relative_to(scratch) and runner_proof['allowed_new_types'] == ['Concat', 'PixelShuffle', 'Reorg']
            and runner_proof['no_gpu_flag_exit'] == 2 and sha(runner) == runner_proof['binary_sha256'],
            'runner dédié différent')
    require(proof['source_sha256'] == SOURCE_SHA and sha(FRAME) == FRAME_SHA and sha(STOCK) == STOCK_SHA and
            sha(scratch / 'oracle.f32') == proof['oracle_sha256'], 'identité différente')
    frame = np.fromfile(FRAME, dtype='<f2').reshape(1, 3, 1080, 1920)
    shape = (1, 3, 2160, 3840)
    oracle = np.fromfile(scratch / 'oracle.f32', dtype='<f4').reshape(shape)
    stock = np.fromfile(STOCK, dtype='<f4').reshape(shape)
    baseline = metrics(stock, oracle)
    dump(out / 'baseline.json', {'stock_sha256': STOCK_SHA, 'oracle_sha256': proof['oracle_sha256'],
                                 'metrics': baseline, 'guards': {'fp32_max_abs': 1e-4, 'fp32_min_db_channel': 80,
                                  'fp16_max_abs_ratio': 1.1, 'fp16_p99_ratio': 1.1, 'fp16_db_loss': .25,
                                  'fp16_min_db_channel': 55},
                                 'scope': 'garde exploratoire contre NVIDIA stock historique, pas qualité vidéo entière'})
    any_failed = False
    for route in routes:
        cell = next(c for c in cpu['cells'] if c['route'] == route)
        param, weights = scratch / f'span.{route}.param', scratch / f'span.{route}.bin'
        require(sha(param) == cell['param_sha256'] and sha(weights) == cell['weights_sha256'], 'paramètres modifiés')
        precision = 'fp32' if route == 'fp32' else 'fp16-storage'
        args = SimpleNamespace(require_gpu=True, runner=runner, device_index=0, vendor='0x10de',
                               device_name='NVIDIA GeForce RTX 4070 Ti', model=param, weights=weights,
                               precision=precision, timeout=90, diagnostic_receipt=None, warmups=3)
        result, runtime = run_ncnn_vulkan(args, frame, shape, 0)
        measured = metrics(result, oracle)
        digest = array_sha(result)
        accepted = gate(precision, measured, baseline)
        dump(out / f'{route}.quality.json', {'metrics': measured, 'runtime': runtime, 'sha256': digest,
                                             'accepted': accepted, 'param_sha256': cell['param_sha256'],
                                             'weights_sha256': cell['weights_sha256']})
        if not accepted:
            any_failed = True
            print(route, 'garde rouge, aucun chrono', flush=True)
            continue
        args.diagnostic_receipt = True
        final, timing = run_ncnn_vulkan(args, frame, shape, 10)
        final_metrics = metrics(final, oracle)
        stable = array_sha(final) == digest and gate(precision, final_metrics, baseline)
        any_failed |= not stable
        dump(out / f'{route}.service.json', {'runtime': timing, 'metrics': final_metrics, 'stable': stable,
                                             'sha256_before': digest, 'sha256_after': array_sha(final),
                                             'scope': 'service hôte résident, bureau actif, diagnostic'})
        print(route, 'PASS' if stable else 'sortie variable', flush=True)
    return int(any_failed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-authorized', action='store_true', required=True)
    p.add_argument('--scratch', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--route', action='append', choices=('fp32', 'storage'))
    a = p.parse_args()
    out, scratch = a.out.resolve(), a.scratch.resolve()
    require(out.parent == HERE and scratch.parent == Path('/dev/shm') and
            scratch.name.startswith('kirari-portable-span-ncnn-'), 'répertoires inattendus')
    out.mkdir()
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1, (ROOT / 'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for lock in (l1, l2):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(scratch, out, a.route or ('fp32', 'storage'))


if __name__ == '__main__':
    raise SystemExit(main())
