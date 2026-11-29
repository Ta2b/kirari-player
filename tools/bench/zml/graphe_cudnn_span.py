#!/usr/bin/env python3
"""Sonde du graphe public cuDNN de c1 SPAN sur Ada, indépendante du lecteur et de PJRT.

Le rapport de precision_span.py fournit les poids et la sortie témoin PJRT FP16.
Une seule exécution de la variante validée est capturée pour compter les noyaux.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import zlib

import numpy as np

if __package__:
    from .couche_span import digest
    from .serie import essai_exclusif
else:
    from couche_span import digest
    from serie import essai_exclusif


def prepare_weights(path, folder):
    raw = path.read_bytes()
    if len(raw) < 40:
        raise ValueError("entête des poids tronquée")
    magic, version, blocks, features, aligned, size, crc, scale = struct.unpack_from("<8sIIIIQII", raw)
    if ((magic, version, blocks, features, aligned, scale) != (b"AJPSPAN8", 2, 8, 64, 64, 2)
            or size != len(raw) - 40 or zlib.crc32(raw[40:]) != crc):
        raise ValueError("paquet Balanced b8f64 invalide")
    start = 40 + 25 * 4 + 64 * 9 * 16 * 2 + 64 * 4
    end = start + 64 * 3 * 3 * 64 * 2
    if len(raw) < end + 64 * 4:
        raise ValueError("premier filtre tronqué")
    (folder / "filtre.fp16").write_bytes(raw[start:end])
    np.frombuffer(raw, dtype="<f4", count=64, offset=end).astype("<f2").tofile(folder / "biais.fp16")


def logged(cmd, log, **kwargs):
    with log.open("w") as stream:
        return subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, **kwargs).returncode


def kernel_names(database):
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        return [s for s, in db.execute("""
            SELECT s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.demangledName=s.id ORDER BY k.start
        """)]


def probe(args, report):
    folder = args.sortie
    reference = json.loads(args.rapport_pjrt.read_text())
    weights = Path(reference["poids"])
    baseline = args.rapport_pjrt.parent / "fp16/direct.fp16"
    if (reference["forme_nhwc"] != [1, 540, 960, 64] or reference["poids_sha256"] != digest(weights)
            or reference["essais"]["fp16"].get("etat") != "mesure"
            or reference["essais"]["fp16"]["TF_FP16_CONV_USE_FP32_COMPUTE"] != "0"
            or baseline.stat().st_size != 540 * 960 * 64 * 2):
        raise ValueError("témoin PJRT de precision_span.py incompatible")
    prepare_weights(weights, folder)
    report.update(poids_sha256=reference["poids_sha256"], temoin_sha256=digest(baseline),
                  entree="std.Random.DefaultPrng/float(f32), graine 0x5350414e du microbanc ZML",
                  disposition="NHWC 1×540×960×64 et KRSC 64×3×3×64, padding zéro 1")
    includes = args.entetes
    if args.archive_cudnn:
        includes = folder / "include"
        includes.mkdir()
        cmd = ["tar", "-xf", args.archive_cudnn, "-C", includes, "--wildcards", "--strip-components=2",
               "*/include/*.h"]
        if logged(cmd, folder / "entetes.log"):
            raise ValueError("extraction des en-têtes cuDNN refusée ; voir entetes.log")
    if not (includes / "cudnn.h").is_file() or not (args.lib_cudnn / "libcudnn.so").is_file():
        raise ValueError("en-têtes et bibliothèques de développement cuDNN requis")
    cuda_lib = args.cuda / "lib64"
    if not cuda_lib.is_dir():
        cuda_lib = args.cuda / "targets/x86_64-linux/lib"
    binary = folder / "sonde-cudnn"
    source = Path(__file__).with_suffix(".cpp")
    command = [args.cxx, "-O2", "-std=c++20", "-I", includes, "-I", args.cuda / "include", source,
               "-L", args.lib_cudnn, "-L", cuda_lib, "-lcudnn", "-lcudart", "-o", binary]
    if logged(command, folder / "compilation.log"):
        raise ValueError("compilation de la sonde refusée ; voir compilation.log")
    report.update(sonde_sha256=digest(binary), source_sha256=digest(source),
                  cudnn_sha256=digest(args.lib_cudnn / "libcudnn.so"))
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(str(p) for p in (args.lib_cudnn, cuda_lib, env.get("LD_LIBRARY_PATH")) if p)
    if not args.classer_b:
        execute_probe(args, folder, report, binary, baseline, env)
        return
    report["protocole"] = {
        "configurations": "toutes les propositions de l'heuristique B",
        "selection": "minimum de la pire médiane sur deux balayages de rangs en ordres inverses, puis contrôle de qualité",
        "chauffe_par_plan_et_par_balayage": 3, "echantillons_par_balayage": args.essais_plan,
        "chauffe_confirmation": args.chauffe, "echantillons_confirmation": args.mesures,
        "tenseurs_et_virtuels": "FP16 pour les deux graphes, biais FP16 identique, ReLU et addition calculés en FP32",
        "reference_cudnn": "https://docs.nvidia.com/deeplearning/cudnn/latest/developer/graph-api.html"}
    report["calcul_convolution"] = {}
    for mode, flag in (("fp16","0"),("fp32","1")):
        control = args.rapport_pjrt.parent / mode / "direct.fp16"
        r = reference["essais"][mode]
        arm = report["calcul_convolution"][mode] = {"etat":"refus"}
        subdir = folder / mode
        subdir.mkdir()
        if (r.get("etat") != "mesure" or r.get("TF_FP16_CONV_USE_FP32_COMPUTE") != flag
                or control.stat().st_size != 540 * 960 * 64 * 2 or digest(control) != r.get("sortie_sha256")):
            raise ValueError(f"{mode} : référence PJRT de même précision incompatible")
        arm["temoin_sha256"] = r["sortie_sha256"]
        try:
            execute_probe(args, subdir, arm, binary, control, env, mode)
        except (OSError,ValueError,sqlite3.Error) as err:
            arm["diagnostic"] = str(err)
    fp16, fp32 = (report["calcul_convolution"][mode] for mode in ("fp16","fp32"))
    if any(arm["etat"] != "mesure_cudnn" for arm in (fp16,fp32)):
        raise ValueError("un balayage n'a pas qualifié de plan ; voir calcul_convolution")
    report["ratio_median_fp16_sur_fp32"] = fp16["temps_gpu_ms"]["mediane"] / fp32["temps_gpu_ms"]["mediane"]
    report["etat"] = "mesure_cudnn"


def execute_probe(args, folder, report, binary, baseline, environment, mode=None):
    env = environment.copy()
    env["CUDNN_LOGLEVEL_DBG"] = "2"
    env["CUDNN_LOGDEST_DBG"] = str(folder / "cudnn.log")
    exe = [binary, args.sortie / "filtre.fp16", args.sortie / "biais.fp16", baseline, str(args.chauffe), str(args.mesures),
           "trace" if args.nsys else "sans-trace"]
    if mode:
        exe += [mode, str(args.essais_plan), folder / "plan-retenu.json"]
        report["candidats"] = {}
    if args.nsys:
        exe = [args.nsys, "profile", "--trace=cuda", "--sample=none", "--capture-range=cudaProfilerApi",
               "--capture-range-end=stop", "--output", folder / "fusion", *exe]
    with essai_exclusif():
        rc = logged(exe, folder / "sonde.log", env=env)
    report.update(plans={}, configurations={}, qualite={})
    durations = []
    for line in (folder / "sonde.log").read_text(errors="replace").splitlines():
        p = line.split("\t")
        if p[0] == "configurations" and len(p) == 4:
            report["configurations"].setdefault(p[1], {})[p[2]] = int(p[3])
        elif p[0] == "configurations_fournies" and len(p) == 4:
            report.setdefault("configurations_fournies", {}).setdefault(p[1], {})[p[2]] = int(p[3])
        elif mode and p[0] == "candidat" and len(p) == 4:
            report["candidats"][p[1]] = {"moteur":int(p[2]), "workspace_octets":int(p[3])}
        elif mode and p[0] == "exclu" and len(p) >= 4:
            report["candidats"].setdefault(p[1], {}).update(exclu=p[2], diagnostic=" ".join(p[3:]))
        elif mode and p[0] == "balayage" and len(p) == args.essais_plan + 3:
            times = list(map(float, p[3:]))
            rounds = report["candidats"][p[1]].setdefault("balayages",{})
            rounds[p[2]] = {"echantillons_ms":times, "mediane_ms":float(np.median(times)),
                            "p95_ms":float(np.percentile(times,95))}
        elif p[0] == "plan" and len(p) == 5:
            report["plans"].setdefault(p[1], {}).update(heuristique=p[2], rang=int(p[3]), workspace_octets=int(p[4]))
        elif p[0] == "moteur_cudnn" and len(p) == 3:
            report["plans"].setdefault(p[1], {})["indice_moteur"] = int(p[2])
        elif p[0] == "qualite" and len(p) == 5:
            report["qualite"][p[1]] = dict(zip(("l2_relative", "l2_bords", "max_abs"), map(float, p[2:]), strict=True))
        elif p[0] == "temps_ms" and len(p) == 2:
            durations.append(float(p[1]))
        elif p[0] == "gpu" and len(p) == 3:
            report["gpu"] = p[1:]
        elif p[0] == "cudnn" and len(p) == 2:
            report["cudnn"] = int(p[1])
        elif p[0] == "refus":
            report["diagnostic"] = line.partition("\t")[2]
    if rc or "biais_relu" not in report["qualite"] or len(durations) != args.mesures:
        raise ValueError(report.get("diagnostic", "sonde incomplète ; voir sonde.log et cudnn.log"))
    if mode:
        serialized = folder / "plan-retenu.json"
        if serialized.is_file():
            report["plan_cudnn_serialise"] = {"chemin": str(serialized), "sha256": digest(serialized)}
        declared = report["configurations"]["biais_relu"]["B"]
        supplied = report["configurations_fournies"]["biais_relu"]["B"]
        if not (0 < supplied <= declared) or set(report["candidats"]) != {str(rank) for rank in range(supplied)}:
            raise ValueError(f"{mode} : couverture des rangs B incomplète")
        for record in report["candidats"].values():
            if "exclu" in record:
                continue
            rounds = record["balayages"]
            if set(rounds) != {"0","1"}:
                raise ValueError(f"{mode} : balayage incomplet")
            record["score_ms"] = max(r["mediane_ms"] for r in rounds.values())
        winner = report["plans"]["biais_relu"]
        qualified = report["candidats"][str(winner["rang"])]
        if (winner.get("indice_moteur", -1) != qualified["moteur"] or winner["workspace_octets"] != qualified["workspace_octets"]
                or not np.isclose(qualified["score_ms"], min(c["score_ms"] for c in report["candidats"].values() if "exclu" not in c), rtol=2e-7)):
            raise ValueError(f"{mode} : le gagnant annoncé ne correspond pas au classement des plans admis")
    report["temps_gpu_ms"] = {"echantillons": len(durations), "mediane": float(np.median(durations)),
                              "p95": float(np.percentile(durations, 95))}
    if args.nsys:
        db = folder / "fusion.sqlite"
        if logged([args.nsys, "export", "--type=sqlite", "--output", db, folder / "fusion.nsys-rep"], folder / "export-nsys.log"):
            raise ValueError("capture CUDA indisponible ; voir export-nsys.log")
        names = kernel_names(db)
        if not names:
            raise ValueError("aucun lancement CUDA dans la capture d'une exécution")
        report.update(noyaux_par_execution=names, un_seul_noyau=len(names) == 1)
    report["etat"] = "mesure_cudnn"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rapport-pjrt", type=Path, required=True)
    parser.add_argument("--lib-cudnn", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--entetes", type=Path)
    source.add_argument("--archive-cudnn", type=Path, help="archive NVIDIA locale, seuls les .h sont extraits")
    parser.add_argument("--cuda", type=Path, default=Path("/opt/cuda"))
    parser.add_argument("--cxx", default="c++")
    parser.add_argument("--nsys", default=shutil.which("nsys"))
    parser.add_argument("--sans-trace", dest="nsys", action="store_const", const=None)
    parser.add_argument("--sortie", type=Path, required=True)
    parser.add_argument("--chauffe", type=int, default=10)
    parser.add_argument("--mesures", type=int, default=50)
    parser.add_argument("--classer-b", action="store_true", help="chronométrer tous les plans B du graphe fusionné, pour convolutions FP16 et FP32")
    parser.add_argument("--essais-plan", type=int, default=9, help="mesures par plan dans chacun des deux balayages, avec --classer-b")
    args = parser.parse_args()
    if args.classer_b and args.essais_plan < 3:
        parser.error("--essais-plan >= 3 est requis pour classer les médianes")
    if args.chauffe < 1 or args.mesures < 1:
        parser.error("chauffe et mesures doivent être positives")
    args.sortie = args.sortie.resolve()
    args.sortie.mkdir(parents=True, exist_ok=False)
    report = {"etat": "refus", "moteur": "graphe cuDNN direct", "trace_cuda": args.nsys}
    try:
        probe(args, report)
    except (OSError, KeyError, ValueError, sqlite3.Error) as err:
        report["diagnostic"] = str(err)
    finally:
        (args.sortie / "rapport.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(report["etat"], report.get("diagnostic", ""), args.sortie / "rapport.json")
    return 0 if report["etat"] == "mesure_cudnn" else 1


if __name__ == "__main__":
    raise SystemExit(main())
