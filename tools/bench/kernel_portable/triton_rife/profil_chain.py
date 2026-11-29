"""Ventile une capture Nsight de RIFE par étape, avec un seul nouvel encodage."""
import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np

from bench_chain import load_plan


def summarize(package, database, replays):
    spec, _, _, launches = load_plan(package)
    plan = [name for name, _ in launches[4:]]
    groups = [name.split("_")[0] if not name.startswith("b4_") else name for name in plan]
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as con:
        rows = con.execute("""
            SELECT s.value, k.start, k.end, k.gridX, k.gridY, k.gridZ,
                   k.graphId, k.graphNodeId, k.streamId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            ORDER BY k.start
        """).fetchall()
    if len(rows) != replays * len(plan):
        raise ValueError(f"Attendu {replays} × {len(plan)} noyaux tracés, reçu {len(rows)}")
    graph_ids = {row[6] for row in rows}
    stream_ids = {row[8] for row in rows}
    if len(graph_ids) != 1 or not next(iter(graph_ids)) or len(stream_ids) != 1:
        raise ValueError("La capture doit couvrir un seul graphe sur un seul flux")
    node_ids = [row[7] for row in rows[:len(plan)]]
    if len(set(node_ids)) != len(plan) or not all(node_ids):
        raise ValueError("Nœuds de graphe manquants")

    groups_ordered = list(dict.fromkeys(groups))
    results = {name: [] for name in (*groups_ordered, "b4", "somme_noyaux", "intervalle_graphe",
                                     "intervalles", "recouvrements")}
    details = {name: [] for name in dict.fromkeys(plan)}
    for start in range(0, len(rows), len(plan)):
        replay = rows[start:start + len(plan)]
        if [row[7] for row in replay] != node_ids:
            raise ValueError("L'ordre des nœuds a changé entre deux rejeux")
        duration = {name: 0 for name in groups_ordered}
        by_label = dict.fromkeys(details, 0)
        covered = 0
        previous_end = replay[0][1]
        for label, group, row in zip(plan, groups, replay, strict=True):
            symbol, begin, end, x, y, z, *_ = row
            kernel = spec["noyaux"][label]
            if tuple(kernel["grille"]) != (x, y, z) or kernel["entree"] not in symbol or end <= begin:
                raise ValueError(f"Tracé différent du plan au lancement {label} : {row}")
            duration[group] += end - begin
            by_label[label] += end - begin
            # Les horodatages de nœuds consécutifs se recouvrent parfois de
            # quelques dizaines de nanosecondes dans la trace.
            covered += max(0, end - max(previous_end, begin))
            previous_end = max(previous_end, end)
        total = sum(duration.values())
        span = previous_end - replay[0][1]
        duration.update(somme_noyaux=total, intervalle_graphe=span, intervalles=span - covered,
                        recouvrements=total - covered,
                        b4=sum(t for name, t in by_label.items() if name.startswith("b4_")))
        for group, value in duration.items():
            results[group].append(value)
        for label, value in by_label.items():
            details[label].append(value)

    def stats(series):
        return {name: {"mediane_ms": round(float(np.median(values)) / 1e6, 6),
                       "p95_ms": round(float(np.quantile(values, 0.95)) / 1e6, 6)}
                for name, values in series.items()}

    return {"rejeux": replays, "lancements_par_rejeu": len(plan), "etapes": stats(results),
            "noyaux": stats(details)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paquet", type=Path)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--rejeux", type=int, default=12)
    args = parser.parse_args()
    if args.rejeux < 1:
        parser.error("Nombre de rejeux invalide")
    print(json.dumps(summarize(args.paquet, args.sqlite, args.rejeux), indent=2))
