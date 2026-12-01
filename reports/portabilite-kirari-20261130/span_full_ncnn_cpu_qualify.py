#!/usr/bin/env python3
"""Compare le SPAN importé NCNN au modèle FP32 indépendant, CPU seulement."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from span_full_ncnn_prepare import FRAME, FRAME_SHA, SOURCE_SHA, require, sha

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'ncnn-mnn'))
sys.path.insert(0, str(HERE / 'ncnn-mnn/runtime-ncnn'))
from probe import run_ncnn


def metrics(out, ref):
    require(out.shape == ref.shape and np.isfinite(out).all(), 'sortie NCNN invalide')
    diff = np.abs(out.astype(np.float64) - ref.astype(np.float64))
    rms = np.sqrt(np.mean(diff * diff, axis=(0, 2, 3)))
    return {'max_abs': float(diff.max()), 'p99_abs': float(np.quantile(diff, .99)),
            'rms': [float(x) for x in rms], 'psnr_db': [float(-20 * np.log10(max(x, 1e-30))) for x in rms],
            'finite': True, 'shape': list(out.shape)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scratch', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    scratch = a.scratch.resolve()
    require(scratch.parent == Path('/dev/shm') and scratch.name.startswith('kirari-portable-span-ncnn-'),
            'scratch inattendu')
    proof = json.loads((scratch / 'prepare.json').read_text())
    require(proof['source_sha256'] == SOURCE_SHA and sha(FRAME) == FRAME_SHA and
            sha(scratch / 'oracle.f32') == proof['oracle_sha256'], 'oracle/entrée différents')
    frame = np.fromfile(FRAME, dtype='<f2').reshape(1, 3, 1080, 1920).astype(np.float32)
    ref = np.fromfile(scratch / 'oracle.f32', dtype='<f4').reshape(1, 3, 2160, 3840)
    cells = []
    for route in ('fp32', 'storage'):
        param, weights = scratch / f'span.{route}.param', scratch / f'span.{route}.bin'
        t = time.monotonic()
        out, info = run_ncnn(param, weights, frame, 2)
        elapsed = time.monotonic() - t
        cell = {'route': route, 'param_sha256': sha(param), 'weights_sha256': sha(weights), 'runtime': info,
                'metrics': metrics(out, ref), 'output_sha256': hashlib.sha256(out.astype('<f4').tobytes()).hexdigest(),
                'cpu_seconds_diagnostic_only': elapsed}
        cells.append(cell)
        print(json.dumps(cell), flush=True)
    with a.out.open('x') as f:
        json.dump({'source': proof, 'scope': 'NCNN CPU FP32 accumulation, deux fichiers de poids, aucune mesure GPU',
                   'cells': cells}, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
