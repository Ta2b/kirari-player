#!/usr/bin/env python3
"""Mesure une convolution 3×3 réelle SPAN Balanced sur le PJRT CUDA du lecteur.

L'option --poids prend le .mlir.poids enregistré par le frontal officiel pour le Balanced b8f64.
Les deux graphes ne divergent que par la convolution. L'entrée FP16 est résidente sur la carte et
chaque durée part du lancement PJRT jusqu'à la disponibilité de sa sortie. Hors composition.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

import numpy as np

if __package__:
    from . import origine
    from .serie import essai_exclusif
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import origine
    from serie import essai_exclusif


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(args, here):
    destination = args.sdk / "kirari_span_layer_bench"
    destination.mkdir(exist_ok=True)
    for source in [here / "span_layer" / name for name in ("block.zig", "gate_pipeline.zig", "block_chain.zig", "stream_rows.zig", "layer.zig", "winograd4.zig", "phase3.zig", "main.zig", "BUILD.bazel")] + [
            here.parents[2] / "src/gpu/zml/sdk/trace.zig", here / "gmflow_match.zig",
            here.parents[2] / "src/gpu/zml/sdk/gmflow_global.zig"]:
        target = destination / source.name
        if not target.is_file() or digest(target) != digest(source):
            shutil.copyfile(source, target)
    command = [args.bazel, *args.bazel_startup_arg]
    if args.bazel_root:
        command += ["--output_user_root=" + str(args.bazel_root)]
    command += ["build", "--config=release", *args.bazel_arg, "//kirari_span_layer_bench:span_layer"]
    with (args.sortie / "compilation.log").open("w") as log:
        subprocess.run(command, cwd=args.sdk, check=True, stdout=log, stderr=subprocess.STDOUT)
    return args.sdk / "bazel-bin/kirari_span_layer_bench/span_layer"


def quality(folder, source="direct", candidate="vertical", seams=0, radius=1, channels=64):
    outputs = [np.memmap(folder / (v + ".fp16"), dtype="<f2", mode="r") for v in (source, candidate)]
    count = 540 * 960 * channels
    if any(len(x) != count for x in outputs):
        raise ValueError(f"taille de sortie différente de 1×540×960×{channels}")
    squared = reference = peak = 0.0
    exact = 0
    chunks = [slice(start, min(start + (1 << 20), count)) for start in range(0, count, 1 << 20)]
    if seams:
        pitch = 960 * channels
        rows = [0, 539] + [row for start in range(seams, 540, seams) for row in range(start-radius, start+radius)]
        chunks = [slice(row*pitch, (row+1)*pitch) for row in rows]
        count = len(rows)*pitch
    for chunk in chunks:
        x, y = [v[chunk].astype(np.float64) for v in outputs]
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("sortie non finie")
        err = x - y
        squared += (err * err).sum()
        reference += (x * x).sum()
        peak = max(peak, float(np.max(np.abs(err))))
        exact += int(np.count_nonzero(err == 0))
    if reference == 0:
        raise ValueError("la convolution de référence a produit une sortie nulle")
    return {"elements": count, "rmse": float(np.sqrt(squared / count)), "relative_l2": float(np.sqrt(squared / reference)),
            "max_abs": peak, "equal_fraction": exact / count}


def records(args, log, report, variants=None):
    timings = {}
    memory_names = "argument output temporary aliased generated_code".split()
    for line in log.splitlines():
        fields = line.split("\t")
        if fields[0] == "device":
            report["device"] = fields[1]
        elif fields[0] == "memory":
            report["memory_bytes"][fields[1]] = dict(zip(memory_names, map(int, fields[2:]), strict=True))
        elif fields[0] == "time":
            _, variant, period, index, ns = fields
            samples = timings.setdefault((variant, int(period)), [])
            if int(index) != len(samples) or int(ns) <= 0:
                raise ValueError("série de mesures invalide")
            samples.append(int(ns) / 1e6)
    if variants is None:
        variants = ["direct", "vertical", "strips"] if args.bandes else ["direct", "vertical"]
    if "device" not in report or set(report["memory_bytes"]) != set(variants):
        raise ValueError("description du périphérique ou statistiques PJRT absentes")
    for period, name in enumerate(variants + list(reversed(variants))):
        values = timings[name, period]
        if len(values) != args.passes:
            raise ValueError("série de mesures incomplète")
        report["rounds"].append({"variant": name, "round": period, "samples": len(values),
                                 "median_ms": statistics.median(values), "p95_ms": float(np.percentile(values, 95))})


def cuda_environment(plugin):
    env = os.environ.copy()
    flags = env.get("XLA_FLAGS", "")
    if "--xla_gpu_cuda_data_dir" not in flags:
        root = str(plugin.parent.parent)
        if any(c in root for c in '"\\\n\r'):
            raise ValueError("chemin du runtime CUDA incompatible avec XLA_FLAGS")
        flags += f' --xla_gpu_cuda_data_dir="{root}"'
    env["XLA_FLAGS"] = flags
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--poids", type=Path, required=True)
    parser.add_argument("--plugin", type=Path, required=True, help="fichier cuda/lib/libzml_cuda.so du lecteur")
    parser.add_argument("--sortie", type=Path, required=True, help="nouveau dossier")
    parser.add_argument("--sdk", type=Path, help="racine des sources ZML épinglées, pour compiler le banc")
    parser.add_argument("--bazel", default="bazel", help="commande Bazel ou chemin de l'exécutable")
    parser.add_argument("--bazel-root", type=Path, help="cache de compilation du SDK")
    parser.add_argument("--bazel-startup-arg", action="append", default=[], help="option précédant la commande build")
    parser.add_argument("--bazel-arg", action="append", default=[], help="option additionnelle du build Bazel")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--porte-etat", action="store_true", help="mesurer le bloc avec la somme latérale dans l’état des bandes du GEMM")
    modes.add_argument("--phases3", action="store_true", help="convolution 3×3 aux neuf origines, dot à accumulateur FP16")
    modes.add_argument("--lignes", action="store_true", help="enchaîner trois blocs en conservant les lignes de convolution entre les bandes")
    modes.add_argument("--chaine-somme", action="store_true", help="porter la somme FP16 et reconstruire le résidu des blocs 2 à 4")
    modes.add_argument("--chaine", action="store_true", help="comparer les blocs 2 à 4 de Balanced dépliés ou en boucle")
    modes.add_argument("--porte-indice", action="store_true", help="indexer la sortie du GEMM par numéro de bande")
    modes.add_argument("--porte2d", action="store_true", help="mesurer le bloc complet avec la projection, le résidu et tanh sur la même grille 2D")
    modes.add_argument("--bloc90", action="store_true", help="comparer le premier bloc complet en pleine carte et par bandes de 90 lignes")
    modes.add_argument("--carre4", action="store_true", help="comparer le Winograd 4×4 par bandes au calcul direct")
    modes.add_argument("--bandes", action="store_true", help="ajouter le Winograd par bandes de 30 lignes dans les deux ordres")
    parser.add_argument("--binaire", type=Path, help="banc Zig déjà compilé, avec ses runfiles")
    parser.add_argument("--passes", type=int, default=100, help="appels par série (quatre séries)")
    parser.add_argument("--chauffe", type=int, default=15, help="appels exclus avant chaque série")
    args = parser.parse_args()
    if args.passes < 2 or args.chauffe < 1:
        parser.error("--passes >= 2 et --chauffe >= 1 sont requis")
    if args.binaire is None and args.sdk is None:
        parser.error("fournir --sdk ou --binaire")
    for key in ("poids", "plugin", "sortie", "sdk", "binaire", "bazel_root"):
        if (value := getattr(args, key)) is not None:
            setattr(args, key, value.absolute())
    if not args.binaire:
        executable = shutil.which(args.bazel)
        if not executable:
            parser.error(f"exécutable Bazel introuvable : {args.bazel}")
        args.bazel = str(Path(executable).absolute())
    if not args.plugin.is_file() or not args.poids.is_file():
        parser.error("le plugin et le paquet de poids doivent exister")
    args.sortie.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    binary = args.binaire or build(args, here)
    mode = ["--" + name.replace("_","-") for name in ("bloc90", "porte2d", "porte_etat", "porte_indice", "chaine", "chaine_somme", "lignes", "phases3", "carre4", "bandes") if getattr(args, name)]
    with (args.sortie / "tracage.log").open("w") as log:
        subprocess.run([binary, "emit", args.poids, args.sortie, *mode], check=True, stdout=log, stderr=subprocess.STDOUT)
    env = cuda_environment(args.plugin)
    flags = env["XLA_FLAGS"]
    log_path = args.sortie / "pjrt.tsv"
    with log_path.open("w") as stream:
        subprocess.run([binary, "measure", args.plugin, args.sortie, str(args.passes), str(args.chauffe), *mode],
                       env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    report = {"layer": "block_1/c1_r.eval_conv+bias+ReLU", "shape_nhwc": [1, 540, 960, 64],
              "weights": str(args.poids), "weights_sha256": digest(args.poids),
              "pjrt_plugin": str(args.plugin), "plugin_sha256": digest(args.plugin), "binary_sha256": digest(binary),
              "XLA_FLAGS": flags, "TF_FP16_CONV_USE_FP32_COMPUTE": env.get("TF_FP16_CONV_USE_FP32_COMPUTE"),
              "warmup_per_round": args.chauffe, "rounds": [], "memory_bytes": {}, "hlo": {}}
    paired = {"--phases3": "phase3", "--porte-indice": "gate_indexed", "--porte-etat": "gate_pipeline", "--bloc90": "strips", "--porte2d": "flat_gate", "--carre4": "square4"}
    variants = ["direct", paired[mode[0]]] if mode and mode[0] in paired else None
    if args.lignes:
        variants = ["direct", "stream_rows"]
        report["layer"] = "Blocs 2, 3 et 4 de SPAN Balanced, en bandes de 45 lignes"
        report["quality_edges"] = quality(args.sortie, candidate="stream_rows", seams=45, radius=9)
    if args.chaine or args.chaine_somme:
        variants = ["direct", "chain_sum" if args.chaine_somme else "chain_loop"]
        report["layer"] = "Blocs 2, 3 et 4 de SPAN Balanced"
    records(args, log_path.read_text(errors="replace"), report, variants)
    report["quality"] = quality(args.sortie, candidate=variants[1] if variants else "vertical")
    if args.bloc90 or args.porte2d or args.porte_etat or args.porte_indice:
        report["layer"] = "block_1 (c1, c2, c3, att_conv, tanh, résiduel)"
    if args.bloc90:
        report["block"] = {"rows_per_band": 90, "bands": 6, "halo": 3}
        report["quality_edges"] = quality(args.sortie, candidate="strips", seams=90, radius=3)
    if args.bandes:
        report["quality_strips_vs_direct"] = quality(args.sortie, "direct", "strips")
        report["quality_strips_vs_vertical"] = quality(args.sortie, "vertical", "strips")
        report["quality_strips_edges_vs_vertical"] = quality(args.sortie, "vertical", "strips", seams=30)
        report["strip"] = {"rows": 30, "bands": 18, "two_phase_maps_logical_bytes": 14745600}
    if args.carre4:
        report["square4"] = {"output_tile": 4, "rows_per_band": 20, "bands": 27, "phases": 36}
    if mode:
        report["memory_details"] = {}
    for name in report["memory_bytes"]:
        [cache] = args.sortie.glob(f"{name}.mlir.*.0.pjrt")
        audit = origine.audit(args.sortie / (name + ".mlir"), cache, args.sortie)
        if audit["stablehlo_custom_calls"]:
            raise ValueError(f"{name} contient un appel externe avant compilation")
        report["hlo"][name] = audit
        if mode:
            from span_layer.memory import inspect_memory
            report["memory_details"].update({name: inspect_memory(cache)})
    result = json.dumps(report, ensure_ascii=False, indent=2)
    (args.sortie / "rapport.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    with essai_exclusif():
        main()
