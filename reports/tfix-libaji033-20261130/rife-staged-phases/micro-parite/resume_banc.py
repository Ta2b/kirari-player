"""Interprète les mesures ABBA selon le seuil fixé avant GPU."""

import csv
import math
from pathlib import Path
import statistics
import sys


SCOPES = ("glue", "joined")
ARMS = ("A1", "B1", "B2", "A2")


def values(handle, arm):
    rows = csv.reader(handle, strict=True)
    if next(rows, None) != ["scope", "sample", "us_per_frame"]:
        raise ValueError(f"{arm} : en-tête CSV invalide")
    parsed = {scope: [] for scope in SCOPES}
    for scope in SCOPES:
        for i in range(12):
            row = next(rows, [])
            if len(row) != 3 or row[:2] != [scope, str(i)]:
                raise ValueError(f"{arm}/{scope} : mesure {i} attendue")
            t = float(row[2])
            if not math.isfinite(t) or t <= 0:
                raise ValueError(f"{arm}/{scope} : temps invalide")
            parsed[scope].append(t)
    if next(rows, None) is not None:
        raise ValueError(f"{arm} : lignes surnuméraires")
    return parsed


def stats(samples):
    q = statistics.quantiles(samples, n=100, method="inclusive")
    return statistics.median(samples), q[94], q[98]


def main(directory, desktop=False):
    runs = {}
    for arm in ARMS:
        with (directory / f"{arm}.csv").open(newline="") as handle:
            runs[arm] = values(handle, arm)
    win, loss = 0, 0
    for scope in SCOPES:
        medians, tails = {}, {}
        for arm in ARMS:
            med, p95, p99 = stats(runs[arm][scope])
            medians[arm] = med
            tails[arm] = p95
            print(f"{scope} {arm} : p50={med:.3f} p95={p95:.3f} p99={p99:.3f} µs")
        slower = 0
        for a, b in (("A1", "B1"), ("A2", "B2")):
            ta, tb = medians[a], medians[b]
            delta = ta - tb
            threshold = max(0.05 * ta, 10.0) if desktop else max(0.01 * ta, 5.0)
            win += delta >= threshold and (not desktop or tails[b] <= 1.03 * tails[a])
            slower += delta <= -threshold
            print(f"{scope} {a}/{b} : {ta:.3f} → {tb:.3f} µs ; gain {delta:+.3f} µs "
                  f"({100 * delta / ta:+.2f} %), seuil {threshold:.3f} µs")
        loss += slower == 2
    if desktop:
        print("Bureau actif — signal à confirmer au repos" if win == 4 else
              "Bureau actif — perte répétée, piste non prioritaire" if loss else "Bureau actif — inconcluant, pas de promotion")
    else:
        print("Poursuite limitée" if win == 4 else "Arrêt" if loss else "Inconcluant — pas de promotion")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != '--desktop-diagnostic'):
        sys.exit("Usage : resume_banc.py DOSSIER_ABBA [--desktop-diagnostic]")
    try:
        main(Path(sys.argv[1]), len(sys.argv) == 3)
    except (OSError, ValueError, csv.Error) as exc:
        sys.exit(str(exc))
