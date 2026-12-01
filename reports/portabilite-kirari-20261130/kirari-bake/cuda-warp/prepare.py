#!/usr/bin/env python3
"""Vérifie la capture CUDA et génère les liaisons pour le rejeu NCNN du warp."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "graph-recipe-probe"))
from recipe import qualify_capture, render_dispatches, require


def prepare(recipe, capture, symbols):
    roles = {"a": 3, "b": 3, "flow": 4, "mask": 1, "tmp": 3, "out": 3}
    resources = recipe["resources"]
    require(set(resources) == set(roles), "ressources hors contrat")
    for role, channels in roles.items():
        resource = resources[role]
        require(resource["dtype"] == "fp16" and resource["layout"] == "NCHW"
                and resource["shape"] == [1, channels, 17, 31]
                and resource["external"] == (role not in {"tmp", "out"}),
                f"contrat de {role} différent")
    require(resources["flow"]["units"] == "pixels", "unité de flot différente")
    operations = recipe["operations"]
    require(len(operations) == 2, "la recette contient deux opérations")
    expected_roles = ((["a", "b", "flow", "mask"], ["tmp"]),
                      (["tmp", "b", "flow", "mask"], ["out"]))
    launch = {"grid": [2, 2, 1], "block": [16, 16, 1], "shared_bytes": 0}
    for op, (reads, writes) in zip(operations, expected_roles, strict=True):
        require(op["reads"] == reads and op["writes"] == writes and op["launch"] == launch,
                "rôles ou dimensions du lancement hors contrat")
    coverage = qualify_capture(recipe, capture, symbols)
    mapped_ids = [coverage["mapping"][op["id"]] for op in operations]
    require(capture["edges"] == [mapped_ids], "dépendance CUDA du flux différente")
    require(all(type(node) is int and 0 <= node <= 0x7FFFFFFF for node in mapped_ids),
            "identifiant CUDA invalide")
    return render_dispatches(recipe) + (
        f"constexpr std::array<int, 2> kCudaEdge{{{mapped_ids[0]}, {mapped_ids[1]}}};\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("recipe", "capture", "symbols", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(prepare(*(json.loads(path.read_text()) for path in
                                     (args.recipe, args.capture, args.symbols))))


if __name__ == "__main__":
    main()
