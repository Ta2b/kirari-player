"""Porte prospective ABBA/BAAB (2 × 48 mesures par voie ; rang supérieur)."""
import argparse
import csv
import math
from pathlib import Path


def summarize(lines):
    rows = {}
    order = 'ABBABAAB'
    for r in csv.reader(lines):
        if not r or r[0] != 'sample':
            continue
        if len(r) != 6 or r[1] != 'block':
            raise ValueError('ligne non conforme')
        arm, window, i, ms = r[2], int(r[3]), int(r[4]), float(r[5])
        if not (0 <= window < 8 and 0 <= i < 24 and arm == order[window] and math.isfinite(ms) and ms > 0):
            raise ValueError('échantillon non conforme')
        if (window, i) in rows:
            raise ValueError('échantillon dupliqué')
        rows[window, i] = ms
    if len(rows) != 192:
        raise ValueError('série incomplète')
    passed = True
    for cycle in range(2):
        stats = {}
        for arm in 'AB':
            v = sorted(ms for (window, _), ms in rows.items() if window//4 == cycle and order[window] == arm)
            assert len(v) == 48
            stats[arm] = [v[math.ceil(q*len(v))-1] for q in (.5,.95,.99)]
        improvements = [1-b/a for a,b in zip(stats['A'],stats['B'])]
        ok = min(improvements[:2]) >= .05 and improvements[2] >= 0
        passed &= ok
        print(f"cycle {cycle+1}: A={stats['A']} B={stats['B']} gains={[round(x*100,3) for x in improvements]}% {'PASS' if ok else 'FAIL'}")
    return passed


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('log', type=Path)
    args = p.parse_args()
    with args.log.open() as f:
        raise SystemExit(0 if summarize(f) else 1)
