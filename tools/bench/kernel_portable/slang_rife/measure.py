"""Chronomètre l’encodeur Slang et vérifie ses étapes face à la référence CPU."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from prepare import STAGES, compare

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slang_tuning"))
from network_times import essai_exclusif, measurements, statistics


def execute(command, log, stages, count, instrumented=False):
    with log.open("w") as file:
        subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, check=True, timeout=120)
    times, rows = measurements(log, stages, count, instrumented)
    if not np.isfinite(times).all() or min(times) <= 0:
        raise ValueError(f"Horodatages invalides dans {log}")
    report = dict(temps=statistics(times))
    if rows:
        report["etapes"] = [dict(noyau=stage, **statistics(samples))
                             for stage, samples in zip(stages, zip(*rows), strict=True)]
    return report


def run(args, temp, name, height, width, stages, count, instrumented, tag):
    output = temp / "features.f16"
    command = [args.banc, args.paquet, args.paquet / f"{name}-rgb.f16", output,
               str(width), str(height), str(count), str(stages)]
    if instrumented:
        command.append("--stages")
    result = execute(command, args.sortie / f"{tag}.log", STAGES[:stages], count, instrumented)
    got = np.fromfile(output, dtype="<f2")
    ref = np.fromfile(args.paquet / f"{name}-reference-{stages - 1}.f16", dtype="<f2")
    quality = compare(got, ref)
    if quality["maximum"] > 0.005 or quality["rms"] > 0.00035:
        raise ValueError(f"{name}, étape {stages} : {quality}")
    result["qualite"] = quality
    return result


def run_residual(args, temp, fixture):
    output = temp / "residual.f16"
    report = {}
    for name, case in fixture["cas"].items():
        height, width, channels = case["forme"]
        if channels != 192:
            raise ValueError("Résidu C192 attendu")
        count = args.iterations if name == "scene" else 8
        command = [args.banc, "--residual", args.paquet, args.paquet / f"{name}-x.f16", output,
                   str(width), str(height), str(count)]
        result = execute(command, args.sortie / f"residual-{name}.log", ("residual",), count)
        gpu = np.fromfile(output, dtype="<f2")
        result["qualite"] = {}
        for ref in ("reference", "onnx"):
            result["qualite"][ref] = compare(gpu, np.fromfile(args.paquet / f"{name}-{ref}.f16", dtype="<f2"))
        if result["qualite"]["reference"]["rms"] > 0.00005 or result["qualite"]["onnx"]["maximum"] > 0.005:
            raise ValueError(f"Écart du résidu C192 sur {name} : {result['qualite']}")
        report[name] = result
    return dict(fixture=fixture, mesure=report)


def controls(args, temp, fixture):
    height, width = fixture["forme"]
    crop_h, crop_w = fixture["recadrage"]
    return {
        name: [run(args, temp, name, h, w, stage, 2, False, f"qualite-{name}-{stage}")["qualite"]
               for stage in range(1, 5)]
        for name, h, w in (("a", height, width), ("b", height, width), ("recadrage", crop_h, crop_w))
    }


def verify_comparison(baseline, candidate, fixture):
    other = json.loads((candidate / "rapport.json").read_text())
    if any(fixture[k] != other[k] for k in ("forme", "recadrage", "modele_sha256", "grille_tuile")):
        raise ValueError("Les deux paquets doivent partager le modèle, les images et les dimensions")
    for path in baseline.iterdir():
        if not path.is_file() or path.suffix == ".metal" or path.name in ("rapport.json", "w0.f16", "rgb.spv"):
            continue
        with path.open("rb") as source, (candidate / path.name).open("rb") as new:
            if file_digest(source, "sha256").digest() != file_digest(new, "sha256").digest():
                raise ValueError(f"Fichier différent hors premier RGB : {path.name}")
    return other


def paired(args, temp, fixture, other):
    height, width = fixture["forme"]
    configs = {"temoin": args, "k32": argparse.Namespace(**{**vars(args), "paquet": args.comparer})}
    result = dict(temoin=fixture, k32=other, precision=controls(configs["k32"], temp, other), resident=[])
    for instrumented, order in ((False, ("temoin", "k32", "k32", "temoin")),
                                (True, ("k32", "temoin", "temoin", "k32"))):
        for index, name in enumerate(order, 1):
            mode = "profil" if instrumented else "entier"
            sample = run(configs[name], temp, "b", height, width, 4, args.iterations, instrumented,
                         f"{mode}-{index}-{name}")
            result["resident"].append(dict(paquet=name, profil=instrumented, **sample))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("banc", type=Path)
    parser.add_argument("paquet", type=Path)
    parser.add_argument("sortie", type=Path)
    parser.add_argument("--iterations", type=int, default=96)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--comparer", type=Path, help="Paquet K32 à alterner avec le témoin")
    mode.add_argument("--residual", action="store_true", help="Mesurer le premier résidu de B0")
    args = parser.parse_args()
    if not 1 <= args.iterations <= 200:
        parser.error("Nombre d'itérations de 1 à 200 attendu")
    args.sortie.mkdir(parents=True, exist_ok=True)
    fixture = json.loads((args.paquet / "rapport.json").read_text())
    other = verify_comparison(args.paquet, args.comparer, fixture) if args.comparer else None
    with essai_exclusif(), tempfile.TemporaryDirectory(dir="/dev/shm", prefix="slang-rife-") as directory:
        temp = Path(directory)
        if args.residual:
            result = run_residual(args, temp, fixture)
        elif other:
            result = paired(args, temp, fixture, other)
        else:
            height, width = fixture["forme"]
            result = {
                "fixture": fixture,
                "precision": controls(args, temp, fixture),
                "resident": [{"profil": instrumented,
                              **run(args, temp, "b", height, width, 4, args.iterations, instrumented,
                                    f"resident-{index}")}
                             for index, instrumented in enumerate((False, True, True, False), 1)],
            }
    if not args.residual:
        result["objectif_mediane_residente_us"] = 130
    (args.sortie / "rapport.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
