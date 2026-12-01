#!/usr/bin/env python3
"""Vérifie que le lecteur a réellement rejoué B3 f16, pas la route de repli."""

import argparse
from pathlib import Path
import re


MARKER = "B3-PROBE option=3->1 bloc4=1 staged=1 fused_end=1 guard=pass"
B4_MARKER = "B4-END-PROBE bloc3=3 bloc4=1 staged=1 fused_end=1->0 guard=pass"


def verify_route(log, separate_end=False):
    if separate_end:
        marker, path, key = B4_MARKER, "bloc 3 mixtes et tête f32, bloc 4 f16, fin à part", "B4-END-PROBE"
    else:
        marker, path, key = MARKER, "bloc 3 f16, bloc 4 f16, fin fondue", "B3-PROBE"
    replay = re.findall(r"^.*RIFE natif repris du verdict gardé \(1920×1088,([^\n]+)", log, re.M)
    markers = [line for line in log.splitlines() if key in line]
    if not markers:
        raise ValueError(f"aucune activation de la variante {key}")
    if len(markers) != len(replay) or any(not line.endswith(marker) for line in markers):
        raise ValueError("une garde ou le contrat B4/fin de route a changé")
    if any(path not in item for item in replay):
        raise ValueError("la route réellement rejouée ne correspond pas à la variante")
    before_export = log.split("export : ", 1)[0]
    if len(markers) <= 1 or before_export.count(marker) <= 1:
        raise ValueError("rejeu de la variante à l'export non attesté")
    return len(markers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--b4-separate-end", action="store_true")
    args = parser.parse_args()
    try:
        count = verify_route(args.log.read_text(errors="replace"), args.b4_separate_end)
    except ValueError as exc:
        parser.exit(1, f"Refus : {exc}\n")
    label = "fin B4 séparée" if args.b4_separate_end else "B3 f16"
    print(f"{label} : {count} restitutions du verdict, garde intacte.")
