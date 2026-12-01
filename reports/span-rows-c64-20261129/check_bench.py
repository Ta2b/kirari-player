"""Règle d'arrêt préétablie pour le banc ABBA et sorties non finies."""
from collections import defaultdict
from pathlib import Path
import csv
import math
import statistics
import sys

times = defaultdict(list)
parity = set()
with Path(sys.argv[1]).open() as file:
    for row in csv.reader(file):
        if row[0] == "parite":
            layer, w, h, band, count, mismatch, bad_a, bad_b = map(int, row[1:])
            assert count == w * h * 64 and not (mismatch or bad_a or bad_b), row
            parity.add((layer, w, h, band))
        elif row[0] == "temps":
            layer, round_, position, kind = map(int, row[1:5])
            duration = float(row[5])
            assert math.isfinite(duration) and duration > 0
            times[layer, round_].append((position, kind, duration))
        else:
            raise ValueError(row)
assert parity == {(k, w, h, b) for k in (1,2) for w,h,b in ((31,17,3),(913,145,31),(960,540,128))}
assert set(times) == {(k, r) for k in (1,2,3) for r in range(5)}
valid = True
for layer in (1,2,3):
    a, b = [], []
    wins = 0
    for r in range(5):
        group = sorted(times[layer,r])
        assert [(pos,kind) for pos,kind,_ in group] == [(0,0),(1,1),(2,1),(3,0)]
        x = [g[2] for g in group if g[1] == 0]
        y = [g[2] for g in group if g[1] == 1]
        a.extend(x); b.extend(y)
        wins += statistics.mean(y) < statistics.mean(x)
    # 10 graph averages of 12 repeats; nearest-rank p95, here the worst observed group.
    med_a, med_b = statistics.median(a), statistics.median(b)
    p95_a, p95_b = max(a), max(b)
    gain = 100*(1-med_b/med_a)
    print(f"C{layer if layer != 3 else '1+C2'}: médiane {med_a:.2f} → {med_b:.2f} µs; gain {gain:.2f} %; p95 {p95_a:.2f} → {p95_b:.2f} µs; ABBA {wins}/5")
    valid &= gain >= 3 and p95_b <= p95_a and wins >= 4
print("Contrôle exploratoire:", "GO" if valid else "STOP")
sys.exit(0 if valid else 1)
