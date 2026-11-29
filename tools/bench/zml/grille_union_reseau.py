#!/usr/bin/env python3
"""Émet les caches privés d'une fusion Union pour comparer dans le lecteur ses deux jonctions GridNet.

Démarrer le lecteur à la taille jugée une première fois pour obtenir le module complet. Reprendre le
même lecteur avec deux profils jetables, chacun alimenté par l'un des dossiers engines/zml produits.
Son journal doit citer le module et l'empreinte PJRT correspondants. Les autres moteurs du profil
peuvent être préparés dès le préchauffage.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import struct
import subprocess

import onnx

from couche_span import digest
from d2_rife import read_case
from grille_union import check_player, gridnet, require
from serie import essai_exclusif


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, required=True, help=".mlir du moteur de fusion chargé par le lecteur")
    parser.add_argument("--modele", type=Path, required=True, help="ONNX spécialisé de cette fusion Union")
    parser.add_argument("--frontal", type=Path, required=True, help="span_frontend du même lecteur")
    parser.add_argument("--sortie", type=Path, required=True, help="nouveau dossier hors des profils du lecteur")
    args = parser.parse_args()
    module = args.module.resolve()
    require(module.suffix == ".mlir" and module.is_file(), "module complet du lecteur attendu")
    source = module.with_suffix(".mlir.kzir")
    metadata = module.with_suffix(".mlir.io")
    require(metadata.is_file(), "métadonnées d'entrées/sorties du lecteur absentes")
    model = onnx.load(args.modele)
    graph, blob = read_case(source)
    chosen = set()
    for block in ("04", "05"):
        nodes, params, cuts, shapes, _, layers, _ = gridnet(model, block)
        proof = check_player(source, nodes, params, cuts, shapes)
        require(proof["inputs"] == shapes, "le modèle et le manifeste doivent partager la résolution")
        chosen.add(layers["up", 1].name)
    require(len(chosen) == 2, "deux remontées distinctes attendues")
    alternatives = deepcopy(graph)
    for n in alternatives["nodes"]:
        if n.get("name") in chosen:
            n["i"][11] = 1

    directory = args.sortie.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    report = {"model_sha256": digest(args.modele), "source": str(module), "mlir_sha256": digest(module),
              "manifest_sha256": digest(source), "io_sha256": digest(metadata), "frontend_sha256": digest(args.frontal),
              "modified_nodes": sorted(chosen), "constants_and_inline_fragments_unchanged": True, "variants": {}}
    for variant in ("direct", "phases"):
        folder = directory / variant / "engines" / "zml"
        folder.mkdir(parents=True)
        dst = folder / module.name
        manifest = folder / source.name
        if variant == "direct":
            shutil.copyfile(source, manifest)
        else:
            header = json.dumps(alternatives, separators=(",", ":"), ensure_ascii=False).encode()
            with manifest.open("xb") as stream:
                stream.write(b"KZMLIR01" + struct.pack("<Q", len(header)))
                stream.write(header)
                stream.write(blob)
        subprocess.run([args.frontal.resolve(), manifest, dst], check=True)
        emitted = digest(dst)
        if variant == "direct":
            require(emitted == report["mlir_sha256"],
                    "le frontal ne reproduit pas le module du lecteur ; vérifier sa version et la provenance")
        else:
            require(emitted != report["mlir_sha256"], "le changement de formulation n'a pas atteint StableHLO")
        shutil.copyfile(metadata, folder / metadata.name)
        report["variants"][variant] = {"module": str(dst), "mlir_sha256": emitted,
                                        "manifest_sha256": digest(manifest)}
    receipt = json.dumps(report, indent=2, ensure_ascii=False)
    (directory / "rapport.json").write_text(receipt + "\n")
    print(receipt)


if __name__ == "__main__":
    with essai_exclusif():
        main()
