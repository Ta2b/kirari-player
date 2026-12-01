#!/usr/bin/env python3
"""ABBA du registre RIFE B2 contre 98b NVOF, mêmes plans, même recette et routes réelles.

Profils privés A/B ensemencés seulement avec les artefacts attestés du banc précédent. Aucun builder ;
le verrou GPU est pris par ce pilote, ne pas l'imbriquer. --validate-only ne lance rien ni ne copie.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib

from nvidia_ablation_e2e import FACTORS, command, compare_runs, configure, digest, pass_order, summarize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/bench/zml"))
from lecture import player_environment, run  # noqa: E402
from serie import essai_exclusif  # noqa: E402

PLAYER_SHA = "98b359853e0e0f6ece5e94b54997f128928093348e0d3973a5d58c0441829e2f"
MODULE_SHA = {"A": "948236d6f4ced4fd1498931e0a06ac27e5664f521bb4b1fc83cdca5782ffb52c",
              "B": "1570fea6a2bb4a684a9e5b7123e1ea7d9ae3fbff0d397071664496f3e67382b1"}
SPAN = "onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
RIFE = "rife/rife_v4.22_lite.onnx"
TFIX = "temporalfix/temporalfix_s1_v1.1_op18_fp16.onnx"
PLAN = re.compile(r"\[prepare\] ([^ \n]+) \d+x\d+ : moteur en cache (aji-v3-[0-9a-f]{64}\.engine)")
GRAPH = re.compile(r"RIFE fusionné : graphes CUDA, (\d+) rejeux, (\d+) captures, (\d+) refusées, "
                   r"(\d+) rejeux refusés, (\d+) (?:lancements directs|directs) faute de place"
                   r"(?:, (\d+) préparations refusées, (\d+) directs imposés)?")
PARTITION = re.compile(r"RIFE fusionné (\d+)×(\d+) : (\d+) clés de chaîne en dernière génération, "
                       r"(\d+) encodages doubles, (\d+) suivants, (\d+) gardés ; encodeur ordinaire "
                       r"(\d+) rejeux, (\d+) captures, (\d+) préparations refusées, (\d+) hors registre, "
                       r"(\d+) contextes résidents \(partition : (true|false)\)")
OPTIONS = ("TensorRT", "f16", "f16 et tête f32", "mixtes et tête f32", "f32")


def read_file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"artefact non régulier : {path}")
    return {"size": path.stat().st_size, "sha256": digest(path)}


def plan_map(log):
    result = {}
    for role, leaf in PLAN.findall(log):
        if role in result and result[role] != leaf:
            raise ValueError(f"plan différent pour la même occurrence : {role}")
        result[role] = leaf
    if len(set(result.values())) != len(result):
        raise ValueError("plan partagé entre rôles inattendus")
    return result


def seed(args):
    source = args.profile_from / "profil/.cache/kirari"
    model_hashes = {name: read_file((args.models / name).resolve()) for name in (SPAN, RIFE, TFIX)}
    rife_prefix = f"rife_v4.22_lite-fusion3-1088x1920-{model_hashes[RIFE]['sha256'][:16]}"
    tfix_prefix = "temporalfix_s1_v1.1_op18_fp16-fusion1-"
    tfix_suffix = f"-half-540x960-{model_hashes[TFIX]['sha256'][:16]}"
    encode = tfix_prefix + "encoder" + tfix_suffix
    window = tfix_prefix + "window" + tfix_suffix
    wanted = {f"{rife_prefix}-{piece}" for piece in ("encode", "bloc0", "bloc1", "bloc2", "bloc3")}
    wanted |= {f"{encode}-encode", *(f"{window}-{piece}" for piece in ("bloc0", "bloc1", "bloc2", "conf"))}
    records = plan_map(args.proof_log.read_text(encoding="utf-8", errors="replace"))
    if args.mode == "hybrid":
        bodies = {key for key in records if re.fullmatch(re.escape(rife_prefix) + r"-encode-body-[0-9a-f]{16}", key)}
        if len(bodies) != 1:
            raise ValueError("preuve du préfixe hybride unique requise")
        wanted |= bodies
    if set(records) != wanted:
        raise ValueError(f"plans du témoin précédent différents de la recette : {set(records) ^ wanted}")
    files = {}
    for leaf in records.values():
        path = source / "engines" / leaf
        info = read_file(path)
        receipt = Path(str(path) + ".sha256")
        fields = receipt.read_text(encoding="ascii").split()
        if len(fields) != 3 or fields[0] != info["sha256"] or int(fields[1]) != info["size"]:
            raise ValueError(f"reçu local non correspondant : {leaf}")
        files[f"engines/{leaf}"] = info
        files[f"engines/{leaf}.sha256"] = read_file(receipt)
        inspector = Path(str(path) + ".layers.json")
        if inspector.is_file():
            files[f"engines/{inspector.name}"] = read_file(inspector)
    span_package = f"{Path(SPAN).stem}-fp16c-{model_hashes[SPAN]['sha256'][:16]}.span8"
    derived = {f"{role}.onnx" for role in records} | {f"{rife_prefix}-motion.rifefused", f"{encode}.tfixfused",
                                                          f"{window}.tfixfused", span_package}
    for name in derived:
        files[f"modeles/{name}"] = read_file(source / "modeles" / name)
    return source, records, files, model_hashes


def verdict_signature(path):
    lines = path.read_text(encoding="ascii").splitlines()
    if len(lines) != 5 or lines[0] != "kirari-rife-natif-verdict 2":
        raise ValueError("verdict natif invalide")
    rows = dict(line.split(" ", 1) for line in lines[1:])
    options = tuple(map(int, rows["options"].split()))
    apart = () if rows["apart"] == "-" else tuple(map(int, rows["apart"].split()))
    if (len(options) != 5 or any(not 0 <= x < len(OPTIONS) for x in options) or not any(options) or
            rows["fused_end"] not in ("0", "1") or not math.isfinite(float(rows["trt_db"])) or
            tuple(sorted(set(apart))) != apart or any(not 0 <= x < 4 or options[x + 1] == 0 for x in apart)):
        raise ValueError("route/verdict mal formés ou aucune pièce native")
    return options, rows["fused_end"], apart


def route_signature(log, mode, cache, qualifying):
    files = sorted(cache.glob("rife-natif-*.verdict"))
    hybrid = "RIFE Lite : encodeur hybride retenu" in log
    if mode in ("trt", "partition"):
        if files or hybrid or re.search(r"RIFE natif (?:retenu|repris du verdict gardé)", log):
            raise ValueError("la route isolée TRT contient du natif")
        return {"options": [0] * 5, "encode_hybrid": False}
    if len(files) != 1 or not hybrid:
        raise ValueError("verdict de route natif unique et encodeur hybride réellement retenu requis")
    options, fused, apart = verdict_signature(files[0])
    route = ", ".join(["encodeur " + OPTIONS[options[0]]] + [f"bloc {i} {OPTIONS[x]}" for i, x in enumerate(options[1:])])
    expected = route + (", fin fondue" if fused == "1" else ", fin à part")
    observed = [(kind, text.strip()) for kind, text in re.findall(
        r"RIFE natif (retenu|repris du verdict gardé) \(1920×1088, ([^;\n]+);", log)]
    if (not observed or any(text not in ((expected,) if kind.startswith("repris") else (route, expected))
                            for kind, text in observed) or
            (not qualifying and any(kind != "repris du verdict gardé" for kind, _ in observed))):
        raise ValueError("route native demandée non effectivement requalifiée/reprise")
    staged = sorted(set(re.findall(r"RIFE natif, bloc (\d+) : colle 32 × 4 [^\n]+\((16 × 4|32 × 4) gardée\)", log)))
    return {"options": options, "fused_end": fused, "apart": apart, "encode_hybrid": hybrid, "staged_glue": staged}


def graph_counts(log):
    actual = [tuple(int(x or 0) for x in row) for row in GRAPH.findall(log)]
    if not actual or not sum(row[0] for row in actual) or not sum(row[1] for row in actual) or any(
            row[2] or row[3] or row[6] for row in actual):
        raise ValueError("captures/rejeux RIFE non prouvés, erreur de capture/rejeu ou ablation directe")
    return actual


def partition_counts(log, enabled):
    matches = PARTITION.findall(log)
    # La ligne de fermeture confirme l'option effective, pas seulement l'argv.
    if not matches or any((row[-1] == "true") != enabled for row in matches):
        raise ValueError("mode partitionné réellement exécuté non attesté")
    marker = "RIFE fusionné : graphes partitionnés, encodeur ordinaire et fin directe" in log
    if marker != enabled:
        raise ValueError("annonce du mode partitionné incohérente")
    fields = ("width", "height", "keys", "both", "second", "none", "encode_replays", "encode_captures",
              "encode_preparation_failures", "encode_overflow", "encode_resident")
    return [dict(zip(fields, map(int, row[:-1]))) | {"partitioned": enabled} for row in matches]


def verify_cache(root, plans, files):
    cache = root / "engines"
    if set(p.name for p in cache.glob("*.engine")) != set(plans.values()) or list(cache.glob("*.build.log")):
        raise ValueError("cache de plans différent du témoin ou constructeur utilisé")
    for name, expected in files.items():
        if name.endswith(".sha256"):  # le lecteur peut rafraîchir la date du reçu, jamais les octets du plan
            continue
        if read_file(root / name) != expected:
            raise ValueError(f"artefact modifié : {name}")


def load_combined():
    path = ROOT / "build/chantier-nvidia/lecture-combinee.py"
    spec = importlib.util.spec_from_file_location("lecture_combinee_abba", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measurement_order(mode, rounds):
    order = [(changed, "warm" if warmup else "measure") for changed, warmup in pass_order(rounds)]
    # Le tuning frais peut annoncer la colle de plusieurs candidats non retenus. Ne comparer la
    # route réellement rejugée qu'après une seconde ouverture, sur le verdict de chaque version.
    return ([(False, "qualify"), (True, "qualify")] + order) if mode == "hybrid" else order


def measure_pass(args, side, binary, base, cache, plans, files, phase, combined):
    data = base.parent / ("reglages-" + base.name)
    configure(data, args)
    text = (data / "play.toml").read_text(encoding="utf-8")
    (data / "play.toml").write_text(text + '\n[updates]\nmode = "never"\n', encoding="utf-8")
    with (data / "play.toml").open("rb") as f:
        settings = tomllib.load(f)
    settings["engines"].pop("install_dir", None)
    args.kirari = binary
    trt_only = args.mode in ("trt", "partition")
    argv = command(args, base, data, False) + ["--rife-hwc8", "--no-rife-native" if trt_only else "--rife-native"]
    if args.mode == "partition" and side == "B":
        argv.append("--rife-partitioned-graphs")
    Path(f"{base}.command.json").write_text(json.dumps(argv, indent=2, ensure_ascii=False))
    env = player_environment(base.parent / f"profile-{side}")
    env["SDL_VIDEODRIVER"] = "wayland"
    for name in ("LD_LIBRARY_PATH", "LD_PRELOAD"):
        env.pop(name, None)
    query = ["nvidia-smi", "--query-gpu=name,pci.bus_id,driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used",
             "--format=csv,noheader,nounits"]
    before = subprocess.check_output(query, text=True, timeout=10).strip()
    run(argv, Path(f"{base}.log"), args.timeout, env)
    after = subprocess.check_output(query, text=True, timeout=10).strip()
    log = Path(f"{base}.log").read_text(encoding="utf-8", errors="replace")
    reading = combined.assess(base, "cuda", "rife422", "rife-trt-blocks" if trt_only else None)
    shown, errors = combined.exact_evidence(base, args, args.hz, reading)
    reading["validation"] += errors
    if "constructeur désactivé" not in log or "construction de aji-v3-" in log or plan_map(log) != plans:
        raise ValueError("plans réellement utilisés différents, cache-only non prouvé")
    if "TensorRT 110300 sur NVIDIA GeForce RTX 4070 Ti (sm 8.9)" not in log or "RIFE mouvement :" not in log:
        raise ValueError("runtime/GPU/route mouvement attendus non prouvés")
    verify_cache(cache, plans, files)
    route = route_signature(log, args.mode, cache / "engines", phase == "qualify")
    signature = {"recipe": settings, "plans": plans, "route": route,
                 "driver": reading.get("driver"), "backend": reading.get("engine"), "span_variant": reading.get("span_variant"),
                 "span": sorted(set(re.findall(r"SPAN FP16 natif chargé : ([^\n]+)", log))),
                 "span_winograd": sorted(set(re.findall(r"SPAN FP16 : Winograd vertical (retenu|écarté)", log))),
                 "tfix": sorted(set(re.findall(r"TemporalFix fusionné chargé : ([^\n]+)", log))),
                 "rife": sorted(set(re.findall(r"RIFE fusionné chargé : ([^\n]+)", log))),
                 "output": sorted(set(re.findall(r"(?:SDR output|HDR10 output \(PQ BT\.2020\))[^\n]*", log)))}
    if not signature["driver"] or not signature["span"] or not signature["tfix"] or not signature["rife"]:
        raise ValueError("signature de recette incomplète")
    verdict = {p.name: digest(p) for p in (cache / "engines").glob("rife-natif-*.verdict")}
    reading.update(presentation=shown, recipe_signature=signature, graph_counters=graph_counts(log), verdict_files=verdict,
                   telemetry_before=before, telemetry_after=after)
    if args.mode == "partition":
        reading["partition_counters"] = partition_counts(log, side == "B")
    return reading


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new", "models", "video", "profile-from", "out", "proof-log"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--mode", choices=("trt", "hybrid", "partition"), default="trt")
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--start", type=float, default=220)
    p.add_argument("--hz", choices=FACTORS, type=int, default=165)
    p.add_argument("--window", default="1280x720")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--grade", action="store_true")
    p.add_argument("--system-hdr", action="store_true")
    p.add_argument("--require-hdr", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    a = p.parse_args()
    if not 1 <= a.rounds <= 5 or not 5 <= a.seconds <= 120 or not math.isfinite(a.start) or a.start < 0 or a.timeout <= a.seconds:
        p.error("durée/fenêtre ou rounds invalides")
    if a.require_hdr and not a.system_hdr:
        p.error("--require-hdr exige --system-hdr")
    a.motion, a.temporal_fix, a.scene_map, a.ablation = "rife422", "light", False, None
    for name in ("old", "new", "models", "video", "profile_from", "out", "proof_log"):
        setattr(a, name, getattr(a, name).resolve())
    if not a.video.is_file():
        raise FileNotFoundError(a.video)
    binaries = {"A": a.old, "B": a.new}
    modules = {side: (path.parent / "kirari_backend_tensorrt.so").resolve(strict=True) for side, path in binaries.items()}
    runtimes = {side: (path.parent / "libnvinfer.so.11").resolve(strict=True) for side, path in binaries.items()}
    if len(set(runtimes.values())) != 1:
        raise ValueError("runtime physique différent entre les bras")
    if a.mode == "partition":
        if binaries["A"] != binaries["B"] or modules["A"] != modules["B"]:
            raise ValueError("partition : le même binaire et module doivent servir aux deux bras")
        player_sha = digest(binaries["A"])
        module_shas = {side: digest(path) for side, path in modules.items()}
    else:
        player_sha, module_shas = PLAYER_SHA, MODULE_SHA
        if any(digest(path) != player_sha for path in binaries.values()) or any(
                digest(path) != module_shas[side] for side, path in modules.items()):
            raise ValueError("binaires/modules/runtime différents de 98b+948 vs 98b+1570")
    source, plans, files, models = seed(a)
    manifest = {"binaries": {k: str(v) for k, v in binaries.items()}, "player_sha256": player_sha,
                "modules": {k: str(v) for k, v in modules.items()}, "module_sha256": module_shas,
                "runtime_same_physical": str(next(iter(runtimes.values()))), "plans": plans,
                "files": files, "models": models, "proof_log": str(a.proof_log), "proof_log_sha256": digest(a.proof_log),
                "seed_bytes_per_profile": sum(row["size"] for row in files.values()),
                "pass_order": measurement_order(a.mode, a.rounds), "recipe": {k: v for k, v in vars(a).items() if not isinstance(v, Path)}}
    if a.validate_only:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0
    if a.out.exists():
        raise FileExistsError(a.out)
    if shutil.disk_usage(a.out.parent).free < 2 * manifest["seed_bytes_per_profile"] + 256 * 1024 * 1024:
        raise ValueError("espace disque insuffisant pour les deux profils isolés et leurs mesures")
    combined = load_combined()
    with essai_exclusif():
        a.out.mkdir(parents=True)
        manifest["video"] = {"path": str(a.video), "sha256": digest(a.video)}
        (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        for side in binaries:
            target = a.out / f"profile-{side}/profil/.cache/kirari"
            for name in files:
                (target / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / name, target / name)
            verify_cache(target, plans, files)
        results, comparisons = [], []
        warm_verdicts = {}
        for i, (changed, phase) in enumerate(measurement_order(a.mode, a.rounds), 1):
            warmup = phase != "measure"
            side = "B" if changed else "A"
            tag = f"{i:02d}-{side}-{phase}"
            base = a.out / tag
            cache = a.out / f"profile-{side}/profil/.cache/kirari"
            print(tag, flush=True)
            try:
                result = measure_pass(a, side, binaries[side], base, cache, plans, files, phase, combined)
                if side not in warm_verdicts:
                    warm_verdicts[side] = result["verdict_files"]
                elif result["verdict_files"] != warm_verdicts[side]:
                    result["validation"].append("verdict changé après chauffe/requalification")
                for previous in results:
                    if phase == "qualify" or previous["phase"] == "qualify":
                        if phase == previous["phase"] == "qualify":
                            first_route = {k:v for k,v in previous["recipe_signature"]["route"].items() if k != "staged_glue"}
                            this_route = {k:v for k,v in result["recipe_signature"]["route"].items() if k != "staged_glue"}
                            if first_route != this_route:
                                result["validation"].append("verdicts indépendants différents : aucune comparaison hybride")
                        continue
                    if previous.get("recipe_signature") != result.get("recipe_signature"):
                        result["validation"].append("route/recette réelle différente : aucun gain B2 comparable")
                    if not previous["warmup"] and not warmup and not previous["validation"] and not result["validation"]:
                        compared = compare_runs(previous, result)
                        comparisons.append({"a": previous["tag"], "b": tag, **compared})
                        result["validation"] += compared["validation"]
            except (OSError, RuntimeError, ValueError, KeyError, ZeroDivisionError, subprocess.SubprocessError) as error:
                result = {"validation": [str(error)]}
            result.update(tag=tag, warmup=warmup, changed=changed, phase=phase)
            results.append(result)
            (a.out / "resultats.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
            (a.out / "comparaisons.json").write_text(json.dumps(comparisons, indent=2, ensure_ascii=False))
            print(tag, result["validation"], flush=True)
            if result["validation"]:
                return 1
        for side, path in modules.items():
            if digest(path) != module_shas[side] or digest(binaries[side]) != player_sha:
                raise ValueError("module/binaire muté pendant ABBA")
        for name, info in files.items():
            if read_file(source / name) != info:
                raise ValueError("cache producteur muté pendant ABBA")
        (a.out / "synthese.json").write_text(json.dumps(summarize(results), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
