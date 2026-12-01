#!/usr/bin/env python3
"""CPU-only validation of a future Vulkan full-SPAN output against the exact shared image."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from prepare import FRAME, FRAME_SHA, ORACLE_SHA, SOURCE, SOURCE_SHA, here, need, root, sha

SHAPE = (1, 3, 2160, 3840)
STOCK = root / 'build/chantier-nvidia/lot0-span-release-abba/native.f32'
STOCK_SHA = 'cc34d3da068775f7afe4f9c6fc097a2d2d8902d163fb39b80e442de6a6a2c942'


def metrics(out, ref):
    # Same per-channel and global definition as span_full_ncnn_cpu_qualify.metrics.
    need(out.shape == ref.shape, 'contrat sortie SPAN')
    if not np.isfinite(out).all():
        return {'finite': False, 'shape': list(out.shape), 'nonfinite': int((~np.isfinite(out)).sum())}
    d = np.abs(out.astype(np.float64) - ref.astype(np.float64))
    rms = np.sqrt(np.mean(d*d, axis=(0,2,3)))
    return {'max_abs': float(d.max()), 'p99_abs': float(np.quantile(d, .99)),
            'rms': [float(x) for x in rms], 'psnr_db': [float(-20*np.log10(max(x, 1e-30))) for x in rms],
            'finite': True, 'shape': list(out.shape)}


def gate_fp16(candidate, baseline):
    # Exactly the exploratory guard in span_full_ncnn_gpu.gate for FP16 storage.
    return bool(candidate['finite'] and candidate['max_abs'] <= 1.1*baseline['max_abs'] and
                candidate['p99_abs'] <= 1.1*baseline['p99_abs'] and
                all(a >= max(55, b-.25) for a,b in zip(candidate['psnr_db'], baseline['psnr_db'])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scratch', type=Path, required=True)
    p.add_argument('--oracle-scratch', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--plan-receipt', type=Path, default=here/'plan-v1.json')
    a = p.parse_args()
    plan = json.loads(a.plan_receipt.read_text())
    scratch = a.scratch.resolve(); oracle_scratch = a.oracle_scratch.resolve()
    need(scratch.parent == Path('/dev/shm') and str(scratch) == plan['scratch'], 'scratch du plan')
    need(a.out.resolve().parent == here and not a.out.exists(), 'reçu neuf dans le dossier du témoin')
    oracle = oracle_scratch/'oracle.f32'; binary = scratch/'vkgraph-full'
    quality = scratch/'quality.f16'; service = scratch/'service.f16'
    need(sha(SOURCE)==SOURCE_SHA==plan['source_sha256'] and sha(FRAME)==FRAME_SHA==plan['image_sha256'] and
         sha(oracle)==ORACLE_SHA==plan['oracle_sha256'] and sha(STOCK)==STOCK_SHA and
         sha(binary)==plan['binary_sha256'] and plan['cpu_plan_exit']==0, 'empreintes de référence')
    want = np.fromfile(oracle, dtype='<f4').reshape(SHAPE)
    need(np.isfinite(want).all(), 'oracle non fini')
    stock = np.fromfile(STOCK, dtype='<f4').reshape(SHAPE)
    baseline = metrics(stock, want)
    got = np.fromfile(quality, dtype='<f2').reshape(SHAPE).astype(np.float32)
    score = metrics(got, want)
    admitted = gate_fp16(score, baseline)
    report = {'scope': 'validation CPU des octets d’une future exécution FP16 Vulkan, pas qualité vidéo entière',
              'source_sha256': SOURCE_SHA, 'image_sha256': FRAME_SHA, 'oracle_sha256': ORACLE_SHA,
              'stock_sha256': STOCK_SHA, 'binary_sha256': plan['binary_sha256'], 'quality_sha256': sha(quality),
              'metrics_stock': baseline, 'metrics_fp16_vulkan': score, 'exploratory_guard': {'passed': admitted,
                 'max_abs_ratio':1.1, 'p99_abs_ratio':1.1, 'db_loss':.25, 'min_db_channel':55},
              'service_admitted': False}
    if service.exists():
        same = sha(service)==report['quality_sha256']
        report['service_output_sha256'] = sha(service)
        report['service_equal_quality'] = same
        timing = Path(str(service)+'.times.csv')
        if admitted and same and timing.exists():
            rows = list(csv.DictReader(timing.open()))
            t = np.asarray([float(r['service_ms']) for r in rows])
            need(len(t)==10 and np.isfinite(t).all() and min(t)>0, 'chrono invalide')
            report['service_admitted'] = True
            report['service_ms'] = {'samples': t.tolist(), 'p50':float(np.quantile(t,.5)),
                                    'p95':float(np.quantile(t,.95)), 'p99':float(np.quantile(t,.99)),
                                    'warmups':3, 'scope':'host enqueue/flush/wait, I/O résidentes; lecture double hors chrono'}
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
