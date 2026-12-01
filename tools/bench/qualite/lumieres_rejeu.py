#!/usr/bin/env python3
"""Résume les mesures CPU de carte_rejeu --mesures-tuiles sur des régions source.

Les régions appartiennent à l'image A de chaque paire. Les tuiles dont le centre est
hors région sont exclues ; aucune vérité terrain n'est déduite de leur classe.
Exemple : lumieres_rejeu.py mesures.log --diviseur 2 --region halo=450,0,198,114
"""
import argparse
import json

import numpy as np


def region(value):
    name, coordinates = value.split("=", 1)
    box = tuple(int(x) for x in coordinates.split(","))
    if len(box) != 4 or min(box[:2]) < 0 or min(box[2:]) <= 0:
        raise argparse.ArgumentTypeError("région attendue : nom=x,y,largeur,hauteur")
    return name, box


def summarize(rows, regions, divisor):
    result = {}
    for name, (x, y, width, height) in regions:
        selected = [r for r in rows if x <= (r[0] + .5) * 16 * divisor < x + width
                    and y <= (r[1] + .5) * 16 * divisor < y + height]
        measured = [r for r in selected if r[4] > 0]
        entry = {"tuiles": len(selected), "mesurees": len(measured),
                 "effets": sum(int(r[2]) == 3 for r in selected)}
        if measured:
            data = np.array(measured)
            moving = data[:, 5]
            agree = np.divide(abs(2 * data[:, 6] - moving), moving,
                              out=np.zeros_like(moving), where=moving > 0)
            sharp = np.divide(data[:, 7], moving, out=np.zeros_like(moving), where=moving > 0)
            kept = np.divide(data[:, 9], data[:, 8], out=np.zeros_like(moving), where=data[:, 8] > 0)
            for label, values in (("mobile", moving), ("accord", agree),
                                  ("bords_par_mobile", sharp), ("ecart_garde", kept),
                                  ("erreur", data[:, 8])):
                entry[label] = {"p50": float(np.percentile(values, 50)),
                                "p95": float(np.percentile(values, 95))}
        result[name] = entry
    return result


def read_pairs(path):
    pairs = []
    current = None
    with open(path, encoding="utf-8") as source:
        for line in source:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "carte":
                current = {"coupe": bool(int(fields[6])), "fondu": bool(int(fields[7])), "rows": []}
                pairs.append(current)
            elif fields[0] == "tuile" and current is not None:
                current["rows"].append([float(x) for x in fields[1:]])
    if not pairs or not any(p["rows"] for p in pairs):
        raise ValueError("aucune mesure de tuile : lancer carte_rejeu avec --mesures-tuiles")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesures")
    parser.add_argument("--region", type=region, required=True, action="append")
    parser.add_argument("--diviseur", type=int, default=2)
    parser.add_argument("--premiere-paire", type=int, default=0)
    args = parser.parse_args()
    if args.diviseur < 1:
        parser.error("diviseur positif requis")
    try:
        pairs = read_pairs(args.mesures)
        result = [{"paire": args.premiere_paire + i, "coupe": p["coupe"], "fondu": p["fondu"],
                   "regions": summarize(p["rows"], args.region, args.diviseur)}
                  for i, p in enumerate(pairs)]
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
