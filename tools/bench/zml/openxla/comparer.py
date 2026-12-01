#!/usr/bin/env python3
"""Compare deux compilateurs PJRT publics sur la première convolution du bloc 1 de SPAN Balanced."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import couche_span
import origine
from serie import essai_exclusif


# Empreinte du microcas déjà mesuré, incluant les constantes et les emplacements du frontal.
DIRECT_SHA256 = "c87b1bef85b45a1cad727166aea09bfa765aa007d590129fe265def762e4e194"
ATTRIBUTE = b'mhlo.frontend_attributes = {kirari_span_c1_accumulator = "fp16_ada_v1"}'
ELEMENTS = 540 * 960 * 64


def annotate(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIRECT_SHA256:
        raise ValueError(f"{path} : source et poids différents du c1 mesuré")
    start = data.index(b"stablehlo.convolution(")
    pos = data.index(b"batch_group_count = ", start)
    if pos > data.index(b"\n", start):
        raise ValueError("attributs de la convolution introuvables")
    return data[:pos] + ATTRIBUTE + b", " + data[pos:]


def require_graph(path, compute):
    graph = json.loads(path.read_text())
    nodes = graph["nodes"]
    sequence = [(node["tag"], node.get("mode"), node.get("compute_data_type")) for node in nodes]
    if sequence != [("CONV_FPROP", None, compute), ("POINTWISE", "ADD", "FLOAT"),
                    ("POINTWISE", "RELU_FWD", "FLOAT")]:
        raise ValueError(f"{path} : graphe cuDNN inattendu {sequence}")
    previous = None
    for node in nodes:
        if previous is not None and previous not in node["inputs"].values():
            raise ValueError(f"{path} : chaîne conv/biais/ReLU interrompue")
        [previous] = node["outputs"].values()
        for ref in [*node["inputs"].values(), previous]:
            if graph["tensors"][str(ref)]["data_type"] != "HALF":
                raise ValueError(f"{path} : tenseur {ref} différent de HALF")
    return {"fichier": str(path), "sha256": couche_span.digest(path), "operations": sequence}


def quality(a, b):
    for path in (a, b):
        if path.stat().st_size != ELEMENTS * 2:
            raise ValueError(f"{path} : taille de sortie incorrecte")
    lhs, rhs = [np.memmap(path, dtype="<f2", mode="r") for path in (a, b)]
    worst = energy = error = 0.0
    count = 0
    for start in range(0, ELEMENTS, 1 << 19):
        x, y = [v[start:start + (1 << 19)].astype(np.float64) for v in (lhs, rhs)]
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("sortie PJRT non finie")
        delta = y - x
        energy += float(np.sum(x*x))
        error += float(np.sum(delta*delta))
        worst = max(worst, float(np.max(np.abs(delta))))
        count += int(np.count_nonzero(x == y))
    if not energy:
        raise ValueError("sortie témoin nulle")
    return {"l2_relative": (error/energy)**0.5, "rmse": (error/ELEMENTS)**0.5,
            "max_abs": worst, "fraction_identique": count/ELEMENTS}


def execute(args, source, arm, index, info):
    folder = args.sortie / f"{index}-{arm}"
    folder.mkdir()
    module = folder / "direct.mlir"
    module.write_bytes(source)
    dump = folder / "dump"
    dump.mkdir()
    env = os.environ.copy()
    # Tous les processus chargent les mêmes bibliothèques et utilisent des caches neufs.
    env["LD_LIBRARY_PATH"] = os.pathsep.join([str(args.runtime/"lib"), env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    env["TF_FP16_CONV_USE_FP32_COMPUTE"] = "1"
    if any(c in str(p) for c in '"\\\r\n' for p in (args.runtime, dump)):
        raise ValueError("caractère non pris en charge dans les chemins de XLA_FLAGS")
    env["XLA_FLAGS"] = (f'--xla_gpu_cuda_data_dir="{args.runtime}" --xla_dump_to="{dump}" '
                        '--xla_dump_hlo_as_text --xla_gpu_experimental_enable_conv_fusion=true '
                        '--xla_gpu_autotune_level=4 --xla_gpu_cudnn_gemm_max_plans=32')
    env["XDG_CACHE_HOME"] = str(folder / "cache")
    env["CUDA_CACHE_PATH"] = str(folder / "cache" / "nv")
    info.update(plugin=str(getattr(args, arm)), XLA_FLAGS=env["XLA_FLAGS"], rounds=[], memory_bytes={})
    log = folder / "pjrt.tsv"
    command = [args.banc, "measure", getattr(args, arm), folder, str(args.passes), str(args.chauffe), "--direct"]
    with log.open("w") as stream:
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    couche_span.records(args, log.read_text(), info, ["direct"])
    [cache] = folder.glob("direct.mlir.*.0.pjrt")
    info["hlo"] = origine.audit(module, cache, folder)
    if info["hlo"]["stablehlo_custom_calls"] or info["hlo"]["hlo_fusions"].get("__cudnn$fusion") != 1:
        raise ValueError("l’exécutable doit contenir exactement une fusion cuDNN issue du StableHLO")
    # Les dumps d'autotuning peuvent inclure des modules extraits. Seul le module de ce microcas compte.
    graphs = sorted(dump.glob("*kirari_span_layer_direct*cudnn_fusion_*.json"))
    if not graphs:
        raise ValueError("dump de la fusion cuDNN du module principal absent")
    info["graphes"] = [require_graph(path, "HALF" if arm == "candidat" else "FLOAT") for path in graphs]
    info["sortie_sha256"] = couche_span.digest(folder / "direct.fp16")
    return folder / "direct.fp16"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "temoin", "candidat", "banc", "runtime", "sortie"):
        parser.add_argument("--"+name, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--passes", type=int, default=80)
    parser.add_argument("--chauffe", type=int, default=15)
    args = parser.parse_args()
    if args.passes < 2 or args.chauffe < 1:
        parser.error("--passes >= 2 et --chauffe >= 1 requis")
    source = annotate(args.source)
    plugins = {arm: couche_span.digest(getattr(args, arm)) for arm in ("temoin", "candidat")}
    if plugins["temoin"] == plugins["candidat"]:
        parser.error("greffons témoin et candidat identiques")
    args.sortie.mkdir(parents=True, exist_ok=False)
    report = {"etat": "incomplet", "source_sha256": DIRECT_SHA256,
              "entree_compilateur_sha256": hashlib.sha256(source).hexdigest(),
              "greffons_sha256": plugins, "banc_sha256": couche_span.digest(args.banc),
              "runtime": str(args.runtime), "passes": args.passes, "chauffe": args.chauffe,
              "graine_entree": "0x5350414e", "passages": []}
    try:
        witness = None
        for index, arm in enumerate(("temoin", "candidat", "candidat", "temoin")):
            info = {"voie": arm}
            report["passages"].append(info)
            sample = execute(args, source, arm, index, info)
            if witness is None:
                witness = sample
            info["qualite_vs_premier_temoin"] = quality(witness, sample)
        report["etat"] = "compile_et_mesure"
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as err:
        report["diagnostic"] = str(err)
        raise
    finally:
        (args.sortie/"rapport.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    with essai_exclusif():
        main()
