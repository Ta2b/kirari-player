#!/usr/bin/env python3
"""Compare les accumulateurs demandés à cuDNN pour la 3×3 c1 du SPAN Balanced.

Le frontal Zig trace la couche une fois. Deux processus PJRT compilent le même StableHLO.
Le biais et ReLU restent dans le réseau et la fusion cuDNN du biais est désactivée des deux côtés.
--nsys enregistre les symboles CUDA effectivement exécutés pendant ces mêmes mesures.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys

if __package__:
    from . import couche_span, origine
    from .serie import essai_exclusif
else:
    import couche_span
    import origine
    from serie import essai_exclusif


PASS = "cudnn-fused-convolution-rewriter"


def no_bias_fusion(flags):
    match = re.search(r"(?:^|\s)--xla_disable_hlo_passes=([^\s]+)", flags)
    if not match:
        return flags + " --xla_disable_hlo_passes=" + PASS
    previous = match[1].strip("\"'").split(",")
    if PASS not in previous:
        previous.append(PASS)
    return flags[:match.start(1)] + ",".join(previous) + flags[match.end(1):]


def periodic_kernels(path, calls):
    # La D2H finale est la lecture de la sortie, après les appels chauffés et chronométrés.
    # Une période doit se répéter autant de fois qu'il y a eu d'appels PJRT. Les plans
    # candidats exécutés pendant l'autotuning précèdent cette séquence.
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        last = db.execute("""
            SELECT globalPid, contextId, start FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind=2 ORDER BY start DESC LIMIT 1
        """).fetchone()
        if last is None:
            return {"etat": "inconnu", "raison": "lecture device→host finale absente"}
        names = [name for (name,) in db.execute("""
            SELECT s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
            WHERE k.globalPid=? AND k.contextId=? AND k.end<=? ORDER BY k.start
        """, last)]
    for size in range(1, min(32, len(names) // calls) + 1):
        cycle = names[-size:]
        if names[-size * calls:] != cycle * calls:
            continue
        # Conventions xMMA explicites seulement. Les noyaux opaques (par exemple Kernel2)
        # demandent un désassemblage du noyau capturé, avec HMMA.*.F16 ou HMMA.*.F32.
        conv = [n for n in cycle if "xmma_fprop" in n]
        accum = None
        if len(conv) == 1:
            m = re.search(r"_f16f16_f16(f16|f32)_\1_", conv[0])
            if m:
                accum = m[1]
        return {"etat": "symbole_xmma" if accum else "inconnu", "accumulateur": accum,
                "symboles_par_appel": cycle, "appels_reconnus": calls}
    return {"etat": "inconnu", "raison": "aucune séquence répétée pour tous les appels"}


def run_case(args, binary, env, name, flag):
    folder = args.sortie / name
    folder.mkdir()
    module = folder / "direct.mlir"
    shutil.copyfile(args.sortie / "direct.mlir", module)
    log = folder / "pjrt.tsv"
    result = {"TF_FP16_CONV_USE_FP32_COMPUTE": flag, "stablehlo_sha256": couche_span.digest(module),
              "rounds": [], "memory_bytes": {}, "journal": str(log)}
    cmd = [binary, "measure", args.plugin, folder, str(args.passes), str(args.chauffe), "--direct"]
    prefix = folder / "capture"
    if args.nsys:
        cmd = [args.nsys, "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
               "--cuda-graph-trace=node", "--output", prefix, *cmd]
    with log.open("w") as stream, essai_exclusif():
        rc = subprocess.run(cmd, env={**env, "TF_FP16_CONV_USE_FP32_COMPUTE": flag},
                            stdout=stream, stderr=subprocess.STDOUT).returncode
    lines = log.read_text(errors="replace")
    no_plan = any(s in lines.lower() for s in ("no supported configs", "no viable convolution algorithms",
                                               "no algorithm worked"))
    if rc or (no_plan and "time\tdirect\t" not in lines):
        reasons = [line for line in lines.splitlines() if
                   any(s in line.lower() for s in ("no supported configs", "no viable", "not_supported",
                                                   "failed", "error:", "unsupported"))]
        result.update(etat="aucun_plan" if no_plan else "erreur", code=rc,
                      diagnostic=(reasons or lines.splitlines())[-8:])
        if no_plan:
            print(f"{name} : cuDNN ne propose aucun plan pour cette forme. Journal {log}", file=sys.stderr)
        return result
    couche_span.records(args, lines, result, ["direct"])
    [cache] = folder.glob("direct.mlir.*.0.pjrt")
    result["hlo"] = origine.audit(module, cache, folder)
    if result["hlo"]["stablehlo_custom_calls"] or result["hlo"]["hlo_custom_calls"] != {"__cudnn$convForward": 1}:
        raise ValueError(f"{name} : le HLO compilé doit contenir une seule convolution cuDNN nue ({cache})")
    result["sortie_sha256"] = couche_span.digest(folder / "direct.fp16")
    result["precision_executee"] = {"etat": "inconnu", "raison": "hors capture CUDA"}
    if args.nsys:
        db = prefix.with_suffix(".sqlite")
        with (folder / "export-nsys.log").open("w") as stream:
            subprocess.run([args.nsys, "export", "--type=sqlite", "--output", db, prefix.with_suffix(".nsys-rep")],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        result["precision_executee"] = periodic_kernels(db, 2 * (args.passes + args.chauffe) + 1)
    result["etat"] = "mesure"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--poids", type=Path, required=True, help="paquet .mlir.poids SPAN Balanced b8f64")
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--sortie", type=Path, required=True, help="nouveau répertoire de résultats")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--binaire", type=Path, help="span_layer compilé avec son répertoire .runfiles")
    source.add_argument("--sdk", type=Path, help="copie de travail du SDK ZML épinglé")
    parser.add_argument("--bazel", default="bazel")
    parser.add_argument("--bazel-root", type=Path)
    parser.add_argument("--bazel-startup-arg", action="append", default=[])
    parser.add_argument("--bazel-arg", action="append", default=[])
    parser.add_argument("--nsys", metavar="EXE", help="exécuter les deux séries sous Nsight Systems")
    parser.add_argument("--passes", type=int, default=100, help="appels par série, deux séries par précision")
    parser.add_argument("--chauffe", type=int, default=15)
    args = parser.parse_args()
    for key in ("poids", "plugin", "sortie", "sdk", "binaire", "bazel_root"):
        if (value := getattr(args, key)) is not None:
            setattr(args, key, value.absolute())
    if args.passes < 2 or args.chauffe < 1:
        parser.error("--passes >= 2 et --chauffe >= 1 sont requis")
    if args.sdk:
        args.bazel = shutil.which(args.bazel)
        if not args.bazel:
            parser.error("exécutable Bazel introuvable")
    if args.nsys:
        args.nsys = shutil.which(args.nsys)
        if not args.nsys:
            parser.error("exécutable Nsight Systems introuvable")
    args.sortie.mkdir(parents=True, exist_ok=False)
    binary = args.binaire or couche_span.build(args, Path(__file__).resolve().parent)
    with (args.sortie / "tracage.log").open("w") as log:
        subprocess.run([binary, "emit", args.poids, args.sortie, "--direct"], stdout=log, stderr=subprocess.STDOUT, check=True)
    env = couche_span.cuda_environment(args.plugin)
    env["XLA_FLAGS"] = no_bias_fusion(env["XLA_FLAGS"])
    report = {"couche": "block_1/c1_r.eval_conv+biais+ReLU", "forme_nhwc": [1, 540, 960, 64],
              "poids": str(args.poids), "plugin": str(args.plugin),
              "poids_sha256": couche_span.digest(args.poids), "plugin_sha256": couche_span.digest(args.plugin),
              "binaire_sha256": couche_span.digest(binary), "XLA_FLAGS": env["XLA_FLAGS"],
              "nsys": args.nsys, "appels_de_chauffe_par_serie": args.chauffe, "essais": {}}
    summary = args.sortie / "rapport.json"
    for name, flag in (("fp32", "1"), ("fp16", "0")):
        try:
            case = run_case(args, binary, env, name, flag)
        except (OSError, ValueError, KeyError, sqlite3.Error, subprocess.CalledProcessError) as err:
            case = {"etat": "erreur", "diagnostic": str(err), "journal": str(args.sortie / name / "pjrt.tsv")}
        report["essais"][name] = case
        summary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if all(r["etat"] == "mesure" for r in report["essais"].values()):
        p95 = {name: max(period["p95_ms"] for period in r["rounds"]) for name, r in report["essais"].items()}
        report["pire_p95_ms"] = p95
        report["rapport_p95_fp32_sur_fp16"] = p95["fp32"] / p95["fp16"]
        try:
            with essai_exclusif():
                report["qualite"] = couche_span.quality(args.sortie, "fp32/direct", "fp16/direct")
        except (OSError, ValueError) as err:
            report["erreur_qualite"] = str(err)
        summary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(summary)
    if "erreur_qualite" in report or any(r["etat"] == "erreur" for r in report["essais"].values()):
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        sys.exit(f"Mesure SPAN interrompue : {err}")
