#!/usr/bin/env python3
"""Compare les 14 sorties du réseau GMFSS Union avant et après le MLP en bandes.

Les bras sont compilés dans des processus distincts. --une-somme ajoute le témoin
stock avec l'option XLA seule, sur les mêmes captures et sans modifier la session du lecteur.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import onnx

from couche_span import cuda_environment, digest
from mlp_gmflow import KEY, RESULT, SHAPE, operations, render, subgraph
from serie import essai_exclusif


def full_module(original, dest, band):
    ops = operations(original)
    graph = subgraph(ops)
    keep, row_ids, x, msg, out = graph
    inner = (set(keep) & row_ids) - {out}
    for key, op in ops.items():
        if key not in keep and inner.intersection(op.args):
            raise ValueError(f"{op.name} consomme un intermédiaire privé du MLP")
    with original.open() as src, dest.open("x") as dst:
        header = src.readline() + src.readline()
        expected = "func.func @main(%arg0: tensor<1x6x1152x1920xf16>) -> ("
        if expected not in header or header.count("xf16>") != 15:
            raise ValueError("module de paire à une entrée et quatorze sorties FP16 attendu")
        dst.write(header)
        replaced = False
        for line in src:
            match = KEY.match(line)
            if match and match[1] in inner | {out}:
                if line.rstrip().endswith("({"):
                    while not next(src).startswith("    })"):
                        pass
                if match[1] == out:
                    dst.write(f'    {out} = func.call @mlp_quart({x}, {msg}) : ({SHAPE}, {SHAPE}) -> {SHAPE} loc("{RESULT}")\n')
                    replaced = True
            elif line == "}\n":
                dst.write(render(graph, True, band, packed=False))
                dst.write(line)
            else:
                dst.write(line)
    if not replaced:
        raise ValueError("remplacement du premier MLP absent")


def compare(direct, other, names, n):
    results = {}
    for idx in range(n):
        for name in names:
            file = f"{idx}-{name}.f16"
            a, b = [np.memmap(d / file, "<f2", mode="r") for d in (direct, other)]
            if a.size == 0 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"sortie non finie ou de taille incohérente : {file}")
            count = int(np.count_nonzero(a.view("<u2") != b.view("<u2")))
            q = {"elements": a.size, "different_bits": count}
            if count:
                diff = a.astype(np.float32) - b
                q.update(max_abs=float(np.abs(diff).max()), rmse=float(np.sqrt(np.mean(np.square(diff, dtype=np.float64)))))
                if name.startswith("motion"):
                    per_channel = diff.reshape(3, -1)
                    q["max_abs_xy_score"] = np.abs(per_channel).max(axis=1).tolist()
                    q["rmse_xy_score"] = np.sqrt(np.mean(np.square(per_channel, dtype=np.float64), axis=1)).tolist()
            results[file] = q
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("module", "modele", "sortie", "lecteur", "plugin"):
        parser.add_argument("--" + key, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--capture", required=True, action="append", type=lambda s: Path(s).resolve())
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--jetons", type=int, choices=(540, 576, 2160))
    mode.add_argument("--module-candidat", type=lambda s: Path(s).resolve(),
                      help="module de la paire déjà tracé par le frontal SDK du lecteur")
    parser.add_argument("--une-somme", action="store_true")
    parser.add_argument("--plans-communs", type=lambda s: Path(s).resolve(),
                        help="fichier neuf pour enregistrer l’autotuning stock et le relire dans les autres bras")
    args = parser.parse_args()
    args.sortie.mkdir(parents=True, exist_ok=False)
    names = [x.name for x in onnx.load(args.modele).graph.output]
    if len(names) != 14 or sum(name.startswith("motion") for name in names) != 6:
        raise ValueError("six sorties de mouvement et quatorze sorties au total attendues")
    spec = {"stock": digest(args.module), "modele": digest(args.modele), "lecteur": digest(args.lecteur),
            "plugin": digest(args.plugin), "captures": [{"file": str(p), "sha256": digest(p)} for p in args.capture],
            "jetons": args.jetons, "flags": {}, "parite": {}}
    if args.module_candidat:
        spec["module_candidat"] = digest(args.module_candidat)
    variants = ["stock", "stock_k1", "bandes"] if args.une_somme else ["stock", "bandes"]
    base = cuda_environment(args.plugin)
    if "force_split_k" in base["XLA_FLAGS"]:
        raise ValueError("le témoin stock doit conserver le choix de split-K par défaut")
    if args.plans_communs and (args.plans_communs.exists() or any(c.isspace() for c in str(args.plans_communs))):
        raise ValueError("le cache d'autotuning doit être un fichier neuf dont le chemin ne contient pas d'espace")
    jobs = []
    for variant in variants:
        directory = args.sortie / variant
        directory.mkdir()
        dest = directory / "paire.mlir"
        if variant == "bandes" and args.module_candidat:
            shutil.copyfile(args.module_candidat, dest)
        elif variant == "bandes":
            full_module(args.module, dest, args.jetons)
        else:
            shutil.copyfile(args.module, dest)
        env = dict(base)
        if args.plans_communs:
            action = "dump_autotune_results_to" if variant == "stock" else "load_autotune_results_from"
            env["XLA_FLAGS"] += f" --xla_gpu_use_new_autotune_cache_format=true --xla_gpu_{action}={args.plans_communs}"
        if args.une_somme and variant != "stock":
            env["XLA_FLAGS"] += " --xla_gpu_experimental_force_split_k=1"
        spec["flags"][variant] = env["XLA_FLAGS"]
        jobs.append((directory, dest, env))
    (args.sortie / "rapport.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False))
    with essai_exclusif():
        for directory, dest, env in jobs:
            with (directory / "pjrt.log").open("w") as log:
                subprocess.run([args.lecteur, args.modele, dest, directory / "sorties", *args.capture],
                               env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    for variant in variants[1:]:
        spec["parite"]["stock/" + variant] = compare(args.sortie / "stock/sorties", args.sortie / variant / "sorties",
                                                      names, len(args.capture))
    if args.plans_communs:
        spec["autotuning_sha256"] = digest(args.plans_communs)
        shutil.copyfile(args.plans_communs, args.sortie / "plans.pb")
    if args.une_somme:
        spec["parite"]["stock_k1/bandes"] = compare(args.sortie / "stock_k1/sorties", args.sortie / "bandes/sorties", names, len(args.capture))
    report = json.dumps(spec, indent=2, ensure_ascii=False)
    (args.sortie / "rapport.json").write_text(report + "\n")
    for pair, tensors in spec["parite"].items():
        print(pair, sum(x["different_bits"] for x in tensors.values()), "/", sum(x["elements"] for x in tensors.values()))
    if any(v["different_bits"] for v in spec["parite"]["stock/bandes"].values()):
        raise ValueError("le réseau en bandes diffère du stock sur les captures")


if __name__ == "__main__":
    main()
