#!/usr/bin/env python3
"""Consommateurs seuls de plans attestés, TFix S3 demi et DistilDRBA T2 entier (Linux local).

Ne fabrique aucun plan ni ne signe : préparer un lecteur/une clé de test et un bundle --strict-provenance
avec nvidia_prebuilt_e2e.py. Les caches consommateurs sont neufs ; GPU uniquement sous le verrou partagé.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import tomllib

from nvidia_prebuilt_e2e import (LOCAL, KEY_HEX, configuration, consumer_bin, essai_exclusif,
                                 first_frame, player_environment, player_run, prepared, sha, write_json)


PORTABLE = re.compile(r"kirari-prebuilt-v1-[0-9a-f]{64}\.engine\Z")
IMPORTED = re.compile(r"plan préconstruit (kirari-prebuilt-v1-[0-9a-f]{64}\.engine) validé")
TFIX = re.compile(r"temporalfix_s3_v1_op18_fp16-fusion1-(encoder|window)-half-540x960-([0-9a-f]{16})-"
                  r"(encode|bloc[012]|conf)\.onnx\Z")
DRBA = re.compile(r"distil_drba_v2_lite-mouvement-t2-([0-9a-f]{16})-1920x1088-t2-[0-9a-f]{16}\.onnx\Z")
DRBA_REQUEST = re.compile(r"\[prepare\] distil_drba_v2_lite-mouvement-t2-[0-9a-f]{16}-(\d+x\d+)-t2-[0-9a-f]{16}")
SPAN_SUPPORT_MODEL = "onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
SPAN_SUPPORT_SOURCE_SHA = "b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c"
SPAN_SUPPORT_PACKAGE = "2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16-fp16c-b308e93c3dda3c4f.span8"
SPAN_SUPPORT_PACKAGE_SHA = "fa58b219d45abd96f9c8ef66bbb4950b7f67b8ff402d2daec06075a68575280f"


def span_support(args):
    """DistilDRBA mouvement exige SPAN avant warp ; ses poids natifs ne sont pas un plan TRT."""
    if args.recipe != "drba-t2-whole":
        if args.span_native_package is not None:
            raise ValueError("paquet SPAN inutile pour la recette TemporalFix isolée")
        return None
    source = args.models / SPAN_SUPPORT_MODEL
    package = args.span_native_package
    if sha(source) != SPAN_SUPPORT_SOURCE_SHA:
        raise ValueError("SPAN de soutien différent du producteur DistilDRBA")
    if (package is None or package.is_symlink() or not package.is_file() or package.name != SPAN_SUPPORT_PACKAGE or
            sha(package) != SPAN_SUPPORT_PACKAGE_SHA):
        raise ValueError("paquet FP16 natif SPAN exact du producteur requis (--span-native-package)")
    return {"model": SPAN_SUPPORT_MODEL, "model_sha256": SPAN_SUPPORT_SOURCE_SHA,
            "package": str(package.resolve(strict=True)), "package_sha256": SPAN_SUPPORT_PACKAGE_SHA,
            "package_name": SPAN_SUPPORT_PACKAGE, "size": package.stat().st_size}


def stage_span_support(cache, support):
    if support is None:
        return
    # Seul le paquet natif attesté ; ne jamais précharger un .engine, même pour le soutien SPAN.
    directory = cache.parent / "modeles"
    if directory.is_symlink():
        raise ValueError("cache de modèles symbolique")
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / support["package_name"]
    if dest.is_symlink():
        raise ValueError("paquet SPAN consommateur symbolique")
    if not dest.exists():
        shutil.copyfile(support["package"], dest)
    if not dest.is_file() or dest.stat().st_size != support["size"] or sha(dest) != support["package_sha256"]:
        raise ValueError("paquet natif SPAN de soutien altéré")


def recipe_plan(recipe, rows):
    """Contrat de la recette et plan à altérer volontairement (dernière pièce TFix)."""
    roles, content, expected = {}, set(), {}
    classes = set()
    for name, row in rows.items():
        leaf = Path(row["local"]).name
        if (not PORTABLE.fullmatch(name) or not LOCAL.fullmatch(leaf) or leaf in expected or
                type(row["size"]) is not int or not 0 < row["size"] <= 8 * 1024**3 or
                not KEY_HEX.fullmatch(row["sha256"])):
            raise ValueError("plan attesté hors contrat ou clé locale en double")
        expected[leaf] = (row["size"], row["sha256"])
        classes.add(tuple(row[key] for key in ("device", "sm", "trt_version", "trt_build", "producer_uuid")))
        if recipe == "tfix-strong-half":
            match = TFIX.fullmatch(row["model"])
            if not match or (match[1] == "encoder") != (match[3] == "encode") or match[3] in roles:
                raise ValueError("pièce TemporalFix hors recette ou en double")
            content.add(match[2])
            roles[match[3]] = name
        elif recipe == "drba-t2-whole" and DRBA.fullmatch(row["model"]) and not roles:
            roles["whole"] = name
        else:
            raise ValueError("plan DistilDRBA hors recette")
    wanted = {"encode", "bloc0", "bloc1", "bloc2", "conf"} if recipe == "tfix-strong-half" else {"whole"}
    if set(roles) != wanted or len(classes) != 1 or (recipe == "tfix-strong-half" and len(content) != 1):
        raise ValueError("recette attestée incomplète ou classes/source mélangées")
    return expected, roles["conf" if recipe == "tfix-strong-half" else "whole"], next(iter(classes))


def bundle_plan(work, bundle, recipe, metadata):
    if bundle.is_symlink():
        raise ValueError("paquet de test symbolique")
    bundle = bundle.resolve(strict=True)
    if not bundle.is_relative_to(work) or not bundle.is_dir():
        raise ValueError("paquet de test extérieur au travail privé")
    proven = bundle.parent / (bundle.name + ".provenance.json")
    if proven.is_symlink() or not proven.is_file():
        raise ValueError("preuve de construction absente ou non régulière")
    evidence = json.loads(proven.read_text(encoding="utf-8"))
    rows = evidence["plans"]
    expected, target, device_class = recipe_plan(recipe, rows)
    manifest_path = bundle / "plans.toml"
    signature = bundle / "plans.toml.sig"
    if any(path.is_symlink() or not path.is_file() for path in (manifest_path, signature)) or not re.fullmatch(
            r"[0-9a-f]{128}\s*", signature.read_text(encoding="ascii")):
        raise ValueError("manifeste ou signature Ed25519 de test absent/non régulier")
    with manifest_path.open("rb") as stream:
        manifest = tomllib.load(stream)
    if manifest.get("version") != 1 or manifest.get("tag") != metadata["tag"] or len(manifest["plan"]) != len(rows) or {
            row["name"]: (row["size"], row["sha256"]) for row in manifest["plan"]} != {
            name: (row["size"], row["sha256"]) for name, row in rows.items()}:
        raise ValueError("manifeste différent de la preuve attestée ou de la version de test")
    for name, row in rows.items():
        path = bundle / name
        if (path.is_symlink() or not path.is_file() or path.stat().st_size != row["size"] or
                sha(path) != row["sha256"]):
            raise ValueError(f"octets du paquet différents de la preuve : {name}")
    return bundle, rows, expected, target, device_class


def configure(settings, recipe):
    configuration(settings, "cuda")
    path = settings / "play.toml"
    text = path.read_text(encoding="utf-8")
    temporal = "strong" if recipe == "tfix-strong-half" else "off"
    if recipe == "tfix-strong-half":
        text = text.replace('upscale = true', 'upscale = false')
    text = text.replace('span_precision = "balanced"', 'span_precision = "balanced"\n'
                        f'temporal_fix = "{temporal}"\ntemporal_fix_full = false')
    text = text.replace('smooth_motion = false', 'smooth_motion = false\nspan_order = "after"\n'
                        'drba_fused = false\nmotion_720p = false\npair_scale = false\n'
                        'motion_precision = "balanced"')
    path.write_text(text + '\n[updates]\nmode = "never"\n', encoding="utf-8")


def command(args, case, bindir, tag, positive, height):
    result = [str(bindir / "kirari"), "play", str(args.video.resolve()), "--debug", "--mute", "--no-resume",
              "--sdr", "--no-scene-map", "--no-span-reuse",
              "--no-span-tiles", "--trt-cache-only", f"--window={args.window}", f"--present={args.present}",
              f"--work-height={height}", f"--start={args.start}", f"--seconds={args.seconds}",
              f"--data-dir={case / ('settings-' + tag)}", f"--stats={case / (tag + '.tsv')}"]
    if args.recipe == "tfix-strong-half":
        result += ["--no-upscale", "--no-span-native", "--rife=0"]
    else:
        result += ["--span-native", f"--model={args.models / SPAN_SUPPORT_MODEL}", "--rife=2", "--motion=drba",
                   f"--rife-model={args.models / 'rife/rife_v4.22_lite.onnx'}"]
    if positive:
        result.append(f"--bench-out={case / (tag + '.toml')}")
    return result


def cache_identity(cache):
    result = {}
    for plan in cache.glob("aji-v3-*.engine"):
        if plan.is_symlink() or not plan.is_file() or not LOCAL.fullmatch(plan.name):
            raise ValueError(f"plan consommateur non régulier : {plan}")
        size, digest = plan.stat().st_size, sha(plan)
        receipt = Path(str(plan) + ".sha256")
        if receipt.is_symlink() or not receipt.is_file():
            raise ValueError(f"reçu local absent : {plan}")
        fields = receipt.read_text(encoding="ascii").split()
        if len(fields) != 3 or fields[0] != digest or fields[1] != str(size):
            raise ValueError(f"reçu local différent des octets publiés : {plan}")
        result[plan.name] = (size, digest)
    return result


def check_route(recipe, text, bench, positive, height, expected, device_class):
    device, sm, trt, _, _ = device_class
    if f"TensorRT {trt} sur {device} (sm {sm})" not in text:
        raise ValueError("classe de runtime/GPU attendue non journalisée")
    tfix = re.search(r"stabilisation temporelle strong fusionnée :[^\n]*réseau à demi-taille", text)
    drba = any(f"moteur DistilDRBA {leaf}" in text for leaf in expected)
    if recipe == "drba-t2-whole":
        dims = set(DRBA_REQUEST.findall(text))
        if ("SPAN FP16 natif chargé" not in text or not dims or
                (("1920x1088" in dims) != (height == 1080))):
            raise ValueError("recette DistilDRBA mouvement (SPAN FP16 avant warp, taille exacte) non demandée")
    if positive:
        with bench.open("rb") as stream:
            reading = tomllib.load(stream)
        stages = [stage["name"] for stage in reading.get("gpu_stage", []) if stage["count"] > 0]
        if (reading.get("gpu") != device or reading.get("engine", "").lower() not in ("cuda", "tensorrt") or
                reading.get("work_height") != height):
            raise ValueError("runtime/format de lecture demandé non confirmé")
        if recipe == "tfix-strong-half":
            if not tfix or not all(any(stage.startswith(prefix) for stage in stages) for prefix in
                                   ("TemporalFix fusionné encodeur", "TemporalFix fusionné fenêtre")):
                raise ValueError("TemporalFix strong demi effectivement exécuté non confirmé")
        elif not drba or "rôle interpolation" not in stages or "RIFE à la place" in text:
            raise ValueError("DistilDRBA entier effectivement exécuté non confirmé")
    elif recipe == "tfix-strong-half":
        if tfix or not re.search(r"stabilisation temporelle refusée[^\n]*lecture sans elle", text):
            raise ValueError("repli TemporalFix non confirmé")
    elif drba or not any(marker in text for marker in ("RIFE à la place", "sans interpolation")):
        raise ValueError("repli DistilDRBA non confirmé")


def play(args, case, bindir, tag, positive, height, expected, device_class, revoked=None):
    configure(case / f"settings-{tag}", args.recipe)
    env = player_environment(case)
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_PRELOAD", None)
    if revoked:
        state = Path(env["XDG_DATA_HOME"]) / "kirari/update.toml"
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(f'revoked_keys = ["{revoked}"]\n', encoding="ascii")
    cache = Path(env["XDG_CACHE_HOME"]) / "kirari/engines"
    stage_span_support(cache, args.span_support)
    log, stats, bench = (case / f"{tag}.{ext}" for ext in ("log", "tsv", "toml"))
    cmd = command(args, case, bindir, tag, positive, height)
    write_json(case / f"{tag}.command.json", cmd)
    start = time.monotonic_ns() // 1000
    launch = case / f"{tag}.launch.json"
    write_json(launch, {"start_us": start, "completed": False})
    player_run(cmd, log, args.timeout, env)
    end = time.monotonic_ns() // 1000
    write_json(launch, {"start_us": start, "end_us": end, "completed": True})
    text = log.read_text(encoding="utf-8", errors="replace")
    if "constructeur désactivé" not in text or "construction de aji-v3-" in text or list(cache.glob("*.build.log")):
        raise ValueError("mode sans constructeur non prouvé")
    result = first_frame(stats, start, end)
    if args.require_feedback and result["first_visible_ms"] is None:
        raise ValueError("aucun retour écran pour nouvelle image")
    check_route(args.recipe, text, bench, positive, height, expected, device_class)
    result.update(tag=tag, height=height, cache=str(cache), plans=cache_identity(cache))
    return result, text


def matrix(args):
    work, metadata, _ = prepared(args.work)
    bundle, rows, expected, target, device_class = bundle_plan(work, args.bundle, args.recipe, metadata)
    args.models = args.models.resolve(strict=True)
    if not args.video.is_file():
        raise ValueError("vidéo absente")
    sources = (["temporalfix/temporalfix_s3_v1_op18_fp16.onnx"] if args.recipe == "tfix-strong-half" else
               ["rife/distil_drba_v2_lite.onnx", "rife/rife_v4.22_lite.onnx", SPAN_SUPPORT_MODEL])
    source_sha = {name: sha(args.models / name) for name in sources}
    sample_model = next(iter(rows.values()))["model"]
    source_prefix = (TFIX.fullmatch(sample_model)[2] if args.recipe == "tfix-strong-half" else
                     DRBA.fullmatch(sample_model)[1])
    if not source_sha[sources[0]].startswith(source_prefix):
        raise ValueError("le modèle source ne correspond pas au préfixe de dérivation attesté")
    args.span_support = span_support(args)
    if args.validate_only:
        print(json.dumps({"expected": expected, "target": target, "class": device_class,
                          "source_graph_sha256": source_sha, "support_span": args.span_support}, indent=2))
        return
    if args.attempt and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", args.attempt):
        raise ValueError("identifiant d'essai invalide")
    prefix = f"reuse-{args.recipe}" + (f"-{args.attempt}" if args.attempt else "")
    results_file = work / f"{prefix}.json"
    if results_file.exists() or results_file.is_symlink():
        raise ValueError("matrice de recette déjà présente, prendre un nouvel espace préparé")
    results = {"recipe": args.recipe, "bundle": str(bundle), "class": device_class,
               "source_graph_sha256": source_sha, "support_span": args.span_support,
               "video_sha256": sha(args.video), "cases": []}
    write_json(results_file, results)
    runs = work / "runs"
    if runs.is_symlink():
        raise ValueError("profils consommateurs symboliques")
    runs.mkdir(exist_ok=True)
    with essai_exclusif():
        for tag, alter, reason in (("signed", None, "plan préconstruit"),
                                   ("altered-plan", "plan", "SHA-256 du plan préconstruit faux"),
                                   ("bad-signature", "signature", "signature du manifeste des plans absente ou fausse"),
                                   ("revoked", None, "signature du manifeste des plans absente ou fausse"),
                                   ("absent", None, "plan TensorRT absent ou invalide"),
                                   ("wrong-shape", None, "plan TensorRT absent ou invalide")):
            typename = f"{prefix}-{tag}"
            case = runs / typename
            case.mkdir()
            bindir = consumer_bin(work, typename, metadata, None if tag == "absent" else bundle, alter, target)
            (bindir / "models").symlink_to(args.models, target_is_directory=True)
            result, text = play(args, case, bindir, tag, tag == "signed", 720 if tag == "wrong-shape" else 1080,
                                expected, device_class, metadata["public_key"] if tag == "revoked" else None)
            imported = set(IMPORTED.findall(text))
            actual = result["plans"]
            if reason not in text:
                raise ValueError(f"motif de résultat non journalisé : {tag}")
            if tag == "signed":
                if imported != set(rows) or actual != expected:
                    raise ValueError("plans froids importés différents de la recette attestée")
            elif tag == "altered-plan":
                allowed = {Path(row["local"]).name: (row["size"], row["sha256"])
                           for name, row in rows.items() if name != target}
                if target in imported or not imported <= set(rows) - {target} or any(
                        allowed.get(leaf) != digest for leaf, digest in actual.items()):
                    raise ValueError("plan altéré ou plan inautorisé publié ; import partiel valide seul permis")
            elif actual or imported:
                raise ValueError(f"import non autorisé : {tag}")
            results["cases"].append(result)
            write_json(results_file, results)
            if tag == "signed":
                warm, warm_log = play(args, case, bindir, "warm", True, 1080, expected, device_class)
                if (IMPORTED.search(warm_log) or warm["plans"] != expected or not all(
                        f"moteur en cache {leaf}" in warm_log for leaf in expected)):
                    raise ValueError("cache chaud non prioritaire ou altéré")
                results["cases"].append(warm)
                write_json(results_file, results)
    if source_sha != {name: sha(args.models / name) for name in sources}:
        raise ValueError("modèle de référence modifié pendant la qualification")
    if args.span_support and sha(Path(args.span_support["package"])) != args.span_support["package_sha256"]:
        raise ValueError("paquet SPAN producteur modifié pendant la qualification")
    print(f"Matrice : {results_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--recipe", choices=("tfix-strong-half", "drba-t2-whole"), required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--span-native-package", type=Path, help="paquet FP16 natif SPAN producteur requis par DRBA mouvement")
    parser.add_argument("--attempt", default="", help="nom d'une reprise dans des profils neufs, conserve les essais précédents")
    parser.add_argument("--window", default="1280x720")
    parser.add_argument("--present", choices=("auto", "wayland", "wait", "open"), default="wayland")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--require-feedback", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    os.umask(0o077)
    try:
        matrix(parser.parse_args())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as error:
        print(f"qualification interrompue : {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
