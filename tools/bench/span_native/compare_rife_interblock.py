"""Numerical gate for a same-stream B1/glue/B2 run, comparing logical FP16 at each role."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def read(path, shape):
    array = np.fromfile(path, dtype='<f2')
    if array.size != math.prod(shape):
        raise ValueError(f'{path}: {array.size} samples, expected {math.prod(shape)}')
    return array.reshape(shape)


def score(a, b):
    finite = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a.astype(np.float32) - b.astype(np.float32))
    rms = np.sqrt(np.mean(np.where(finite, d * d, np.inf), axis=(0, 2, 3), dtype=np.float64))
    total_rms = float(np.sqrt(np.mean(np.square(rms))))
    psnr = lambda x: None if x == 0 or not math.isfinite(x) else -20 * math.log10(x)
    return {'nonfinite': int(np.count_nonzero(~finite)),
            'exact': bool(np.array_equal(a.view(np.uint16), b.view(np.uint16))),
            'exact_fraction': float(np.mean(a.view(np.uint16) == b.view(np.uint16))),
            'max_abs': float(np.max(d[finite])) if finite.any() else None,
            'p99_abs': float(np.quantile(d[finite], .99)) if finite.any() else None,
            'rms': total_rms if math.isfinite(total_rms) else None,
            'psnr_peak1_db': psnr(total_rms),
            'channel_rms': [float(x) if math.isfinite(x) else None for x in rms],
            'channel_psnr_peak1_db': [psnr(float(x)) for x in rms]}


def gate(reference, challenger, min_psnr, max_regression_db):
    ceiling = 10 ** (-min_psnr / 20)
    relax = 10 ** (max_regression_db / 20)
    return reference['nonfinite'] == challenger['nonfinite'] == 0 and all(
        x is not None and y is not None and y <= ceiling and y <= x * relax + 1e-12
        for x, y in zip(reference['channel_rms'], challenger['channel_rms']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--time', required=True, choices=['0.25', '0.75'])
    p.add_argument('--verify', type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--min-psnr', type=float, default=55)
    p.add_argument('--max-regression-db', type=float, default=0,
                   help='screening tolerance per channel versus the CPU oracle; 0 means no loss')
    args = p.parse_args()
    entry = json.loads(args.manifest.read_text())['times'][args.time]['oracle']
    rows = {}
    for role, key in [('y1', 'y_first'), ('x2', 'x_next'), ('y2', 'y_next')]:
        spec = entry[key]
        oracle = read(Path(spec['path']), spec['shape'])
        baseline = read(args.verify / f'baseline-{role}.f16', spec['shape'])
        row = {'baseline_cpu': score(oracle, baseline)}
        if role != 'x2':
            fused = read(args.verify / f'fused-{role}.f16', spec['shape'])
            row['fused_cpu'] = score(oracle, fused)
            row['fused_baseline'] = score(baseline, fused)
            row['eligible'] = gate(row['baseline_cpu'], row['fused_cpu'], args.min_psnr, args.max_regression_db)
        rows[role] = row
    output = {'time': args.time, 'min_psnr_peak1_db': args.min_psnr,
              'max_regression_db_per_channel': args.max_regression_db, 'roles': rows,
              'bit_identical_to_baseline': all(rows[k]['fused_baseline']['exact'] for k in ('y1', 'y2')),
              'eligible_for_timing': all(rows[k]['eligible'] for k in ('y1', 'y2'))}
    encoded = json.dumps(output, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(encoded)
    print(encoded)
    return 0 if output['eligible_for_timing'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
