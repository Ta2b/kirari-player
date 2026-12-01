#!/usr/bin/env python3
"""Mesure chaque modèle demandé en lecture réelle, à réglages et résolution identiques sur NVIDIA."""

from serie import essai_exclusif

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tomllib
import shutil
import subprocess
import sys
import time

from lecture import compare_frames, configuration, frames, player_environment, presentation, run


def modules_sdk_actifs(journal, cache, model, interop):
    """Résout les noms de l'exécution, même si d'autres variantes du modèle restent en cache."""
    from origine import read_source
    reseaux = {name for name, _, _ in interop if name == model.stem or name.startswith(model.stem + "-")}
    nommes = set(re.findall(r"\bmoteur [^\r\n]+? ([^/\\\s]+\.mlir)[ \t]*$", journal, re.M))
    modules = []
    for reseau in sorted(reseaux):
        noms = [name for name in nommes if Path(name).stem == reseau or
                re.fullmatch(re.escape(reseau) + r"-[a-f\d]{16}\.mlir", name)]
        if not noms:
            raise ValueError(f"aucun module chargé nommé dans le journal pour {reseau}")
        for name in sorted(noms):
            module = cache / name
            with module.open("rb") as stream:
                start = stream.read(1024)
            if not re.search(rb"module @kirari_(?:motion|span(?:_balanced_gate8(?:_projection)?|_performance_gate5)?|upscale|temporal|gmfss)\b", start):
                raise ValueError(f"le frontal Zig du SDK n’a pas émis {name}")
            _, appels = read_source(module)
            if appels:
                raise ValueError(f"{name} contient un appel externe explicite : {', '.join(appels)}")
            modules.append((module, start))
    if not modules:
        raise ValueError(f"aucun module exécuté pour {model.stem}")
    return modules


def programmes_residents(modules):
    programmes = {}
    for module, _ in modules:
        fichiers = list(module.parent.glob(module.name + ".*.pjrt"))
        if len(fichiers) != 1 or fichiers[0].stat().st_size == 0:
            raise ValueError(f"{module.name} : un seul exécutable PJRT sérialisé est requis")
        suffixe = fichiers[0].name[len(module.name):]
        if not re.fullmatch(r"\.[a-f0-9]{16}\.\d+\.pjrt", suffixe):
            raise ValueError(f"suffixe du cache PJRT inattendu : {suffixe}")
        programmes[(empreinte(module), suffixe)] = fichiers[0]
    return programmes


def partager_programmes(temoin, candidat, dossier):
    if not temoin or temoin.keys() != candidat.keys():
        raise ValueError("le transport doit être comparé avec les mêmes modules StableHLO sur le même appareil")
    attendus = {}
    for cle, origine in temoin.items():
        cible = candidat[cle]
        # Les deux lecteurs sont arrêtés. Le cache isolé du candidat garde son propre chemin et sa clé.
        temporaire = cible.with_suffix(".preparation")
        shutil.copyfile(origine, temporaire)
        temporaire.replace(cible)
        attendus[cle] = empreinte(origine)
        if empreinte(cible) != attendus[cle]:
            raise ValueError(f"exécutable partagé incomplet : {cible}")
    (dossier / "programmes-identiques.json").write_text(json.dumps([
        {"sha256_stablehlo": cle[0], "suffixe_pjrt": cle[1], "sha256_pjrt": signature,
         "temoin": str(temoin[cle]), "candidat": str(candidat[cle])} for cle, signature in attendus.items()
    ], indent=2) + "\n")
    return attendus


def measure(args, folder, model, label, iteration, clip=None, export=None):
    witness = label == "zml-témoin"
    tete_artcnn = model in args.tetes_artcnn
    canaux_alignes = model in args.canaux
    if witness and model in args.derives:
        # Le préchauffage passe aussi ici. Le témoin reçoit l'ONNX dont la dérivation
        # a été contrôlée avant les mesures, même si les deux lecteurs sont le même binaire.
        model = Path(args.derives[model]["source"])
    engine = "zml" if witness else label
    profile_root = args.out / "témoin" if witness else args.out
    env = player_environment(profile_root)
    if label == "zml" and args.xla_option_candidat:
        env["XLA_FLAGS"] = " ".join(filter(None, [env.get("XLA_FLAGS"), *args.xla_option_candidat]))
    motion = "drba" if model.name.startswith("distil_drba") else "rife" if model.name.startswith("rife") else None
    data = folder / label
    if not data.exists():
        configuration(data, engine)
    files = folder / (f"export-{label}" if export else f"{label}-{iteration}")
    height = args.motion_height if motion else args.height
    binary = args.kirari_zml_temoin if witness else args.kirari if engine == "zml" else args.kirari_cuda
    # L'export FFV1 contrôle les pixels et les PTS. La présentation de sa fenêtre
    # n'a pas besoin de demander au compositeur l'heure d'affichage.
    present_mode = "open" if export else "auto"
    options = ["--debug", "--mute", "--sdr", "--no-resume", "--no-span-reuse", "--no-scene-map",
               "--no-span-tiles", f"--present={present_mode}", f"--window={args.window}", f"--seconds={1 if export else args.seconds}",
               f"--work-height={height}", f"--data-dir={data}", f"--stats={files}.tsv", f"--bench-out={files}.toml"]
    if motion:
        rife = model if motion == "rife" else model.parent / "rife_v4.22_lite.onnx"
        if not rife.is_file():
            raise ValueError(f"{rife} requis pour sélectionner le dossier des interpolateurs")
        if args.rife_image and motion == "rife":
            options.append("--rife-image")
        if args.sans_restauration:
            options.append("--no-restore-lines")
        options.extend(["--no-upscale", f"--rife={args.facteur}", f"--motion={motion}", f"--rife-model={rife}"])
    else:
        options.extend(["--rife=0", f"--model={model}",
                        "--span-native" if engine == "cuda-natif" else "--no-span-native"])
    if export:
        if any(c in str(export) for c in ",;"):
            raise ValueError(f"chemin incompatible avec --keys : {export}")
        options.append(f"--keys=0.5:export-lossless={export}")
    log = Path(f"{files}.log")
    command = [str(binary), "play", str(clip or (args.motion_video if motion else args.video)), *options]
    if args.trace_zml and not export and iteration != "préchauffage":
        granularity = "node" if args.trace_noeuds else "graph"
        domains = ["--trace=cuda,nvtx,vulkan", "--vulkan-gpu-workload=none"] if args.trace_vulkan else ["--trace=cuda,nvtx"]
        command = ["nsys", "profile", "--sample=none", "--cpuctxsw=none", *domains,
                   f"--cuda-graph-trace={granularity}", f"--output={files}", *command]
    launched_us = time.monotonic_ns() // 1000
    run(command, log, args.timeout, env)
    with Path(f"{files}.toml").open("rb") as stream:
        read = tomllib.load(stream)
    text = log.read_text(errors="replace")
    if (args.gpu not in read["gpu"] or read["work_height"] != height or
            ("tensorrt" if engine == "cuda-natif" else engine) not in read["engine"].lower()):
        raise ValueError(f"moteur, GPU ou hauteur inattendus dans {log.name}")
    if motion == "rife" and read["rife_model"] != model.name:
        raise ValueError(f"RIFE demandé {model.name}, obtenu {read['rife_model']}")
    if motion == "rife" and args.rife_image and re.search(r"interop · zml [^\n]*-mouvement-", text):
        raise ValueError(f"la variante mouvement s’est substituée au graphe image dans {log.name}")
    if not motion and not re.search(r"SPAN ×2 · " + re.escape(model.stem), text):
        raise ValueError(f"modèle d’agrandissement différent dans {log.name}")
    if not motion and "_SPANF3_" in model.name and engine == "cuda-natif" and read.get("span_variant") != "FP16 native":
        raise ValueError(f"SPAN natif absent de {log.name}")
    if motion == "drba" and not re.search(rf"DistilDRBA ×{args.facteur}\b", text):
        raise ValueError(f"DistilDRBA absent du journal {log.name}")
    if engine == "zml":
        interop = re.findall(r"interop · zml ([^\n]*?) : [^\n]* pour (\d+)/(\d+) passes", text)
        if not interop or any(int(a) != int(b) or int(a) == 0 for _, a, b in interop):
            raise ValueError(f"partage GPU incomplet dans {log.name}")
        if not any(model.stem in name for name, _, _ in interop):
            raise ValueError(f"réseau {model.stem} absent du profil PJRT")
        if args.exiger_sdk:
            modules = modules_sdk_actifs(text, Path(env["XDG_CACHE_HOME"]) / "kirari/engines/zml", model, interop)
            if args.meme_programme_pjrt:
                programmes = programmes_residents(modules)
                if iteration == "préchauffage":
                    args.programmes[model, label] = programmes
                elif {cle: empreinte(f) for cle, f in programmes.items()} != args.signatures[model]:
                    raise ValueError(f"exécutable PJRT changé pendant {log.name}")
            grid = args.grilles.get(model) if not witness else None
            permutation = args.permutations.get(model) if not witness else None
            coarse_flow = args.flots.get(model) if not witness else None
            for module, start in modules:
                if tete_artcnn and (b"kirari_artcnn_tete/interieur" in module.read_bytes()) == witness:
                    raise ValueError(f"{module.name} : tête ArtCNN attendue absente du bras {label}")
                if canaux_alignes:
                    from canaux_rife425 import verify_manifest
                    verify_manifest(module, 28 if witness else 32)
                if permutation:
                    from permutation_rife import verify_manifest
                    verify_manifest(module, permutation)
                if coarse_flow:
                    from flot_rife425 import verify_manifest
                    verify_manifest(module)
                if grid:
                    shape = "x".join(map(str, grid["entree"]))
                    entry = rb"func\.func\s+(?:public\s+)?@main\(\s*%\w+\s*:\s*tensor<"
                    end = rb"xf16>(?:\s+loc\([^)]*\))?\s*\)\s*->"
                    if not re.search(entry + shape.encode() + end, start):
                        raise ValueError(f"{module.name} : entrée unique {shape} FP16 absente")
    if export:
        chain = next((line for line in text.splitlines() if "export : " in line and "FFV1" in line), "")
        if not chain or (engine == "zml" and not re.search(r"interop · zml [^\n]+ pour [1-9]\d*/[1-9]\d* passes", text.split(chain, 1)[1])):
            raise ValueError(f"chaîne d’export absente dans {log.name}")
        if motion and ("DistilDRBA" if motion == "drba" else "RIFE") not in chain:
            raise ValueError(f"interpolateur absent de l’export dans {log.name}")
        return
    role = "rôle interpolation" if motion else "rôle agrandissement"
    stages = [s for s in read.get("gpu_stage", []) if s["name"] == role and s["count"]]
    if stages:
        p95 = max(s["p95_ms"] for s in stages)
    elif engine == "zml":
        samples = re.findall(r"profil · zml [^\n]*" + re.escape(model.stem) + r"[^\n]* : médiane [0-9.]+ ms, p95 ([0-9.]+) ms", text)
        if len(samples) != 1:
            raise ValueError(f"temps du rôle entier absent dans {log.name}")
        p95 = float(samples[0])
    else:
        raise ValueError(f"profil du rôle absent dans {log.name}")
    screen = presentation(files)
    # Sous Linux, steady_clock du lecteur et time.monotonic utilisent CLOCK_MONOTONIC.
    first_ms = (screen["first_fresh_host_us"] - launched_us) / 1000 if sys.platform == "linux" else None
    missed = 100 * read["missing"] / (read["new_frames"] + read["missing"])
    elapsed = read.get("playback_elapsed_us", 0)
    return {"fps": screen["fresh_fps"], "missed": missed, "p95": p95, "frames": read["new_frames"],
            "first_ms": first_ms, "visible": screen["visible_fps"], "confirmed": screen["feedback"],
            "media_s": screen["media_span_us"] / 1e6, "wall_s": screen["presentation_span_us"] / 1e6,
            "calls": sum(stage["count"] for stage in stages) if stages else None,
            "session_fps": read["new_frames"] * 1e6 / elapsed if elapsed > 0 else None}


def export_quality(args, folder, model):
    motion = model.name.startswith(("rife", "distil_drba"))
    copies = {}
    witness = "zml-témoin" if args.kirari_zml_temoin and not args.reference else "cuda-natif"
    if args.zml_seul and not args.reference and not args.kirari_zml_temoin:
        return None
    if args.reference:
        ref_dir = args.reference / model.stem
        if ref_dir.is_dir():
            clip = args.reference / ("extrait-mouvement.mkv" if motion else "extrait-agrandissement.mkv")
        elif not motion and model.name == "2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx":
            ref_dir = args.reference
            clip = ref_dir / "source-qualité.mkv"
        else:
            return None
        reference = ref_dir / "qualité-cuda-natif.mkv"
        if not clip.is_file() or not reference.is_file():
            return None
        if motion and not args.rife_image and (ref_dir / "cuda-natif-1.log").is_file() and model.name.startswith("rife"):
            baseline = (ref_dir / "cuda-natif-1.log").read_text(errors="replace")
            if "RIFE mouvement : estimé" not in baseline:
                raise ValueError("la référence conserve la sortie image du réseau")
        if motion and args.rife_image and (ref_dir / "cuda-natif-1.log").is_file() and model.name.startswith("rife"):
            baseline = (ref_dir / "cuda-natif-1.log").read_text(errors="replace")
            if "RIFE mouvement : estimé" in baseline:
                return None
        copies["cuda-natif"] = reference
        engines = ("zml",)
    else:
        clip = args.out / ("extrait-mouvement.mkv" if motion else "extrait-agrandissement.mkv")
        if not clip.exists():
            run([args.ffmpeg, "-nostdin", "-hide_banner", "-i", str(args.motion_video if motion else args.video),
                 "-t", str(args.quality_seconds), "-map", "0:v:0", "-an", "-sn", "-c:v", "ffv1", str(clip)],
                clip.with_suffix(".log"), args.timeout)
        engines = (witness, "zml")
    for engine in engines:
        dest = folder / f"qualité-{engine}.mkv"
        measure(args, folder, model, engine, 0, clip=clip, export=dest)
        copies[engine] = dest
    fmt, pts = frames(args, copies[witness])
    if frames(args, copies["zml"]) != (fmt, pts):
        raise ValueError("PTS, dimensions ou format différents dans les deux exports")
    if not re.fullmatch(r"(?:yuv\w*|gbrp)10(?:le|be)", fmt["pix_fmt"]):
        raise ValueError(f"format 10 bits attendu, obtenu {fmt['pix_fmt']}")
    if motion and len(pts) <= len(frames(args, clip)[1]):
        raise ValueError("aucune image intermédiaire supplémentaire dans les exports")
    score = compare_frames(args, copies["zml"], copies[witness], len(pts), model.stem)
    return score, len(pts), witness


def timed_model(args, folder, model):
    readings = {"zml": []} if args.zml_seul else {"zml": [], "cuda-natif": []}
    if args.kirari_zml_temoin:
        readings = {"zml-témoin": [], "zml": []}
    errors = {}
    if args.prechauffer or args.trace_zml:
        for engine in readings:
            with essai_exclusif():
                measure(args, folder, model, engine, "préchauffage")
    if args.meme_programme_pjrt:
        args.signatures[model] = partager_programmes(args.programmes[model, "zml-témoin"],
                                                    args.programmes[model, "zml"], folder)
    for index in range(args.passes):
        for engine in list(readings)[::1 if index % 2 == 0 else -1]:
            if engine in errors:
                continue
            print(model.name, engine, index + 1, flush=True)
            try:
                with essai_exclusif():
                    readings[engine].append(measure(args, folder, model, engine, index + 1))
            except (OSError, KeyError, ValueError, RuntimeError) as error:
                errors[engine] = str(error)
    return readings, errors


def empreinte(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("kirari", "video", "motion-video", "out"):
        parser.add_argument("--" + key, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--kirari-zml-temoin", type=lambda s: Path(s).resolve(), help="lecteur témoin à cache indépendant et ordre alterné ; avec un ONNX dérivé, le témoin reçoit l'original")
    parser.add_argument("--kirari-cuda", type=lambda s: Path(s).resolve())
    parser.add_argument("--xla-option-candidat", action="append", default=[], metavar="OPTION",
                        help="option GPU XLA additionnelle du seul candidat, avec --kirari-zml-temoin")
    parser.add_argument("--exiger-sdk", action="store_true", help="vérifier le nom du module émis par le frontal Zig officiel")
    parser.add_argument("--meme-programme-pjrt", action="store_true", help="comparer le transport de deux lecteurs avec le même exécutable PJRT figé après préchauffage")
    parser.add_argument("--trace-zml", action="store_true", help="préchauffer un seul modèle puis tracer sa lecture avec Nsight Systems")
    parser.add_argument("--trace-noeuds", action="store_true", help="identifier les noyaux de chaque graphe CUDA dans la capture instrumentée")
    parser.add_argument("--trace-vulkan", action="store_true", help="capturer aussi les appels Vulkan du lecteur côté hôte")
    parser.add_argument("--prechauffer", action="store_true", help="ouvrir le lecteur une première fois par moteur pour préparer les caches avant les mesures")
    parser.add_argument("--zml-seul", action="store_true", help="mesurer uniquement le candidat ZML")
    parser.add_argument("--reference", type=lambda s: Path(s).resolve(), help="répertoire du banc de référence conservé")
    parser.add_argument("--models", nargs="+", required=True, type=lambda s: Path(s).resolve())
    variantes = parser.add_mutually_exclusive_group()
    variantes.add_argument("--tete-artcnn-source", type=lambda s: Path(s).resolve(),
                           help="dossier des ArtCNN originaux avant composition de la tête 5×5")
    variantes.add_argument("--canaux-rife425-source", type=lambda s: Path(s).resolve(),
                           help="dossier du 4.25 original avant l’alignement des 28 canaux de D1 sur 32")
    variantes.add_argument("--permutation-rife-source", type=lambda s: Path(s).resolve(),
                        help="dossier du 4.22 lite original pour vérifier la permutation des canaux du dernier bloc")
    variantes.add_argument("--grille-rife-source", type=lambda s: Path(s).resolve(),
                        help="dossier des ONNX 11 plans témoins des dérivés à 7 plans")
    variantes.add_argument("--flot-rife425-source", type=lambda s: Path(s).resolve(),
                        help="dossier du 4.25 original pour vérifier la somme des deux flots au huitième")
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--motion-height", type=int, default=720)
    parser.add_argument("--facteur", type=int, choices=range(2, 11), default=2, help="multiplicateur demandé à l’interpolation")
    parser.add_argument("--sans-restauration", action="store_true", help="couper la restauration des traits dans les deux voies d’interpolation")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--rife-image", action="store_true", help="exécuter la sortie image du graphe RIFE complet")

    parser.add_argument("--seed-engines",type=Path,help="cache local à copier dans le profil isolé avant le banc")
    parser.add_argument("--window", default="1600x900")
    parser.add_argument("--seconds", type=int, default=15)
    parser.add_argument("--passes", type=int, default=2, help="0 pour rejouer uniquement les exports de qualité")
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--quality-seconds", type=int, default=0, help="durée de l’export comparé, 0 pour chronométrer seul")
    parser.add_argument("--quality-db", type=float, default=50.0)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    args.programmes, args.signatures = {}, {}
    if args.meme_programme_pjrt:
        if not (args.zml_seul and args.exiger_sdk and args.prechauffer and args.kirari_zml_temoin) or args.xla_option_candidat:
            parser.error("--meme-programme-pjrt requiert deux lecteurs SDK ZML préchauffés avec les mêmes réglages XLA")
        if any((args.tete_artcnn_source, args.canaux_rife425_source, args.permutation_rife_source, args.grille_rife_source, args.flot_rife425_source)):
            parser.error("le contrôle de transport requiert le même modèle pour les deux lecteurs")
        plugins = [b.parent / "zml/cuda/lib/libzml_cuda.so" for b in (args.kirari, args.kirari_zml_temoin)]
        if not all(p.is_file() for p in plugins) or empreinte(plugins[0]) != empreinte(plugins[1]):
            parser.error("les deux lecteurs doivent utiliser le même greffon PJRT CUDA local")
    if args.xla_option_candidat and (not args.kirari_zml_temoin or
            not all(re.fullmatch(r"--xla_gpu_[a-z0-9_]+=[+-]?[a-zA-Z0-9_.-]+(?:,[+-]?[a-zA-Z0-9_.-]+)*", opt) for opt in args.xla_option_candidat)):
        parser.error("--xla-option-candidat requiert --kirari-zml-temoin et une option --xla_gpu_nom=valeur")
    if args.kirari_zml_temoin:
        if not args.zml_seul or args.seed_engines or not args.kirari_zml_temoin.is_file():
            parser.error("--kirari-zml-temoin exige un lecteur existant et --zml-seul avec caches indépendants")
        if args.trace_zml and not args.meme_programme_pjrt:
            parser.error("la trace comparée de deux lecteurs exige --meme-programme-pjrt")
        if not args.trace_zml and args.passes < 2:
            parser.error("la comparaison de lecture exige au moins deux passages alternés")
    if args.trace_zml and (not args.zml_seul or len(args.models) != 1 or args.passes != 1):
        parser.error("--trace-zml exige --zml-seul, un modèle et --passes=1")
    if (args.trace_noeuds or args.trace_vulkan) and not args.trace_zml:
        parser.error("--trace-noeuds et --trace-vulkan exigent --trace-zml")
    if not args.zml_seul and not args.kirari_cuda:
        parser.error("--kirari-cuda requis pour un comparatif")
    if args.reference and not args.zml_seul:
        parser.error("--reference s’utilise avec --zml-seul")
    if any((args.tete_artcnn_source, args.canaux_rife425_source, args.flot_rife425_source, args.permutation_rife_source, args.grille_rife_source)) and not (args.zml_seul and args.exiger_sdk):
        parser.error("la vérification d’un graphe dérivé exige --zml-seul et --exiger-sdk")
    args.tetes_artcnn = {}
    if args.tete_artcnn_source:
        from tete_artcnn import verify_for_bench
        args.tetes_artcnn = {p: verify_for_bench(p, args.tete_artcnn_source / p.name) for p in args.models}
    args.canaux = {}
    args.grilles = {}
    args.permutations = {}
    args.flots = {}
    if args.canaux_rife425_source:
        from canaux_rife425 import verify_for_bench
        args.canaux = {p: verify_for_bench(p, args.canaux_rife425_source / p.name) for p in args.models}
    if args.flot_rife425_source:
        from flot_rife425 import verify_for_bench
        args.flots = {p: verify_for_bench(p, args.flot_rife425_source / p.name) for p in args.models}
    if args.permutation_rife_source:
        from permutation_rife import verify_for_bench
        args.permutations = {p: verify_for_bench(p, args.permutation_rife_source / p.name) for p in args.models}
    if args.grille_rife_source:
        from grille_rife import verify_for_bench
        args.grilles = {p: verify_for_bench(p, args.grille_rife_source / p.name) for p in args.models}
    args.derives = {**args.grilles, **args.permutations, **args.flots, **args.canaux, **args.tetes_artcnn}
    if args.passes < 0 or min(args.seconds, args.height, args.motion_height) < 1:
        parser.error("durées et hauteurs positives et nombre de passages positif ou nul requis")
    if args.passes == 0 and (args.quality_seconds <= 0 or args.prechauffer or (args.zml_seul and not args.reference)):
        parser.error("un contrôle sans chronométrage requiert --quality-seconds et une référence pour ZML seul")
    if any(not p.is_file() for p in [args.kirari, args.video, args.motion_video, *args.models]) or (not args.zml_seul and not args.kirari_cuda.is_file()):
        parser.error("fichier de banc absent")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.seed_engines:
        cache=Path(player_environment(args.out)["XDG_CACHE_HOME"]) / "kirari/engines"
        cache.mkdir(parents=True)
        for source in args.seed_engines.iterdir():
            if source.is_file() and not source.is_symlink() and source.suffix in {".engine",".cache",".verdict"}:
                if sys.platform.startswith("linux"):
                    subprocess.run(["cp","--reflink=auto","--",str(source),str(cache/source.name)],check=True)
                else:
                    shutil.copyfile(source,cache/source.name)
    binaries = [args.kirari] if args.zml_seul else [args.kirari, args.kirari_cuda]
    if args.kirari_zml_temoin:
        binaries.append(args.kirari_zml_temoin)
        (args.out / "témoin").mkdir()
    inputs = [*binaries, args.video, args.motion_video, *args.models,
              *(Path(info["source"]) for info in args.derives.values())]
    for binary in binaries:
        inputs.extend(binary.parent.glob("kirari_backend_*"))
        frontend = binary.parent / "zml/frontend/span_frontend"
        if frontend.is_file():
            inputs.append(frontend)
    digests = {name: empreinte(name) for name in dict.fromkeys(inputs)}
    for info in args.derives.values():
        if digests[Path(info["source"])] != info["source_sha256"]:
            raise ValueError(f"{info['source']} a changé depuis la vérification du graphe dérivé")
    if args.reference and (args.reference / "SHA256").is_file():
        previous = {Path(path): digest for digest, path in (line.split("  ", 1) for line in (args.reference / "SHA256").read_text().splitlines())}
        for path in [args.video, args.motion_video, *args.models]:
            if path in previous and previous[path] != digests[path]:
                raise ValueError(f"poids ou source modifiés depuis la référence : {path}")
        for path in args.models:
            expected = args.derives[path]["source_sha256"] if path in args.derives else digests[path]
            if not any(p.name == path.name and h == expected for p, h in previous.items()):
                raise ValueError(f"{path} : export source absent des SHA-256 de la référence")
    elif args.reference and args.derives:
        raise ValueError(f"{args.reference} : fichier SHA256 de la référence absent")
    (args.out / "SHA256").write_text("".join(f"{digest}  {name}\n" for name, digest in digests.items()))
    # Ces réglages lus au démarrage de PJRT changent le HLO optimisé à source identique.
    # Chaque mesure dispose déjà de son propre cache et garde le TOML détaillé de chaque passage.
    switches = ("XLA_FLAGS", "TF_FP16_CONV_USE_FP32_COMPUTE")
    (args.out / "configuration.json").write_text(json.dumps({
        "compilateur": {name: os.environ.get(name) for name in switches},
        "options_xla_candidat": args.xla_option_candidat,
        "frontal_sdk_exige": args.exiger_sdk,
        "tetes_artcnn": {p.name: data for p, data in args.tetes_artcnn.items()},
        "grilles_rife": {p.name: data for p, data in args.grilles.items()},
        "permutations_rife": {p.name: data for p, data in args.permutations.items()},
        "canaux_rife425": {p.name: data for p, data in args.canaux.items()},
        "flots_rife425": {p.name: data for p, data in args.flots.items()},
        "reference": str(args.reference) if args.reference else None,
        "presentation_lecture": "auto",
        "presentation_export": "open",
        "arguments": sys.argv[1:],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    kinds = {"drba" if m.name.startswith("distil_drba") else "rife" if m.name.startswith("rife") else "span"
             for m in args.models}
    setup = [f"Fenêtre {args.window}."]
    if "span" in kinds:
        setup.append(f"Agrandissement à partir de {args.height}p, sans interpolation ni réemploi SPAN.")
    if kinds & {"rife", "drba"}:
        setup.append(f"Interpolation ×{args.facteur} à {args.motion_height}p, sans agrandissement.")
        if args.sans_restauration:
            setup.append("Restauration des traits désactivée.")
    if "rife" in kinds:
        setup.append("RIFE avec graphe image complet." if args.rife_image else "RIFE avec le réglage de lecture usuel.")
    lines = [f"# Lecture sur {args.gpu}", "", f"{args.passes} passage(s) de {args.seconds} s au maximum. "
             + " ".join(setup) + " Pire passage par indicateur.",
             "", "| Modèle | Moteur | Images neuves/s soumises | Manquées (%) | Rôle p95 (ms) |",
             "|---|---|---:|---:|---:|"]
    details = []
    failure = False
    for model in args.models:
        folder = args.out / model.stem
        folder.mkdir()
        readings, errors = timed_model(args, folder, model)
        failure |= bool(errors)
        if args.trace_zml:
            lines.append(f"| {model.stem} | Trace instrumentée Nsight | — | — | — |")
        for engine, samples in readings.items():
            if engine in errors:
                lines.append(f"| {model.stem} | {engine} | — | — | {errors[engine]} |")
            elif samples:
                fps = min(s["fps"] for s in samples)
                missing = max(s["missed"] for s in samples)
                p95 = max(s["p95"] for s in samples)
                lines.append(f"| {model.stem} | {engine} | {fps:.2f} | {missing:.2f} | {p95:.2f} |")
                for i, sample in enumerate(samples, 1):
                    session_rate = sample["session_fps"]
                    rate = f"{session_rate:.2f}" if session_rate is not None else "—"
                    calls = sample["calls"] if sample["calls"] is not None else "—"
                    start = f"{sample['first_ms']:.1f}" if sample["first_ms"] is not None else "—"
                    spans = f"{sample['media_s']:.3f} / {sample['wall_s']:.3f}"
                    visible = f"{sample['visible']:.2f}" if sample["visible"] is not None else "—"
                    details.append(f"| {model.stem} | {engine} | {i} | {sample['frames']} | {calls} | {rate} | {start} | {spans} | {visible} | {sample['confirmed']} |")
        if args.quality_seconds and not errors:
            try:
                with essai_exclusif():
                    result = export_quality(args, folder, model)
                if result is None:
                    lines.append(f"| {model.stem} | Référence qualité à cette configuration | — | — | — |")
                else:
                    score, count, witness = result
                    lines.append(f"| {model.stem} | PSNR minimal contre {witness}, {count} images | — | — | {score:.2f} dB |")
                    failure |= score < args.quality_db
            except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                lines.append(f"| {model.stem} | Qualité | — | — | {error} |")
                failure = True
        counts = ["", "La première cadence couvre l’intervalle entre les images neuves. La cadence sur la session inclut aussi l’attente avant la première image et après la dernière. Le tiret indique un compteur absent du lecteur.", "",
                  "Sous Linux, le délai de démarrage va du lancement du processus au retour de la première présentation d’image neuve. Il inclut la préparation des moteurs.", "",
                  "Les deux durées couvrent les mêmes images fraîches, de la première à la dernière. Le compteur de manquées se limite aux PTS parcourus.", "",
                  "| Modèle | Moteur | Passage | Images neuves | Mesures du rôle | Images neuves/s sur la session | Démarrage (ms) | Durée média / hôte (s) | Images neuves/s confirmées | Images neuves confirmées |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|", *details] if details else []
        (args.out / "rapport.md").write_text("\n".join(lines + counts) + "\n")
    if any(empreinte(path) != digest for path, digest in digests.items()):
        raise RuntimeError("un fichier de mesure a changé pendant le banc")
    return int(failure)


if __name__ == "__main__":
    raise SystemExit(main())
