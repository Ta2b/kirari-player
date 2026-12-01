"""Qualification FFV1 SDR puis HDR du même verdict stock/CRD, sans copie de cache."""
import argparse
from fractions import Fraction
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import subprocess

from chain_abba import (ROOT, PLAN, combine, essai_exclusif, physical_gpu, idle, plans, verdicts,
                        player_environment, run, sha)

SPEC = importlib.util.spec_from_file_location("export_reference", ROOT / "build/chantier-nvidia/qualifier-export-combine.py")
REFERENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REFERENCE)
SOURCE_SHA = "00fc7e6ebbc4c45394b5d57b6937295fa51e68b44b087a75aae2e0be71bd050a"
SOURCE_PTS = [0, 42, 83, 125, 167, 209, 250, 292, 334, 375, 417, 459,
              501, 542, 584, 626, 667, 709, 751, 792, 834, 876, 918, 959]
MODEL_SHA = {"425": "de0fb71ae50fe082eb3903fd5cf752063dea5e9fd61e8bbf3c4577e11b877c9c",
             "422": "8b30b93ef8ab0b3cd1bb8905ad8b911eb887ff4b2900558eb1914d99568e2ca5"}
NATIVE_OPTIONS = ("TensorRT", "f16", "f16 et tête f32", "mixtes et tête f32", "f32")
VERDICT_NAME = re.compile(r"rife-natif-[0-9a-f]{16}\.verdict")
ROUTE = re.compile(r"RIFE natif repris du verdict gardé \(([^;\n]+) ; chaîne contre TensorRT ([\d.]+) dB, ([\d.]+) au verdict")


def parse_verdict(path, model):
    lines = path.read_text(encoding="ascii").splitlines()
    if len(lines) < 7 or lines[0] != "kirari-rife-natif-verdict 3":
        raise ValueError("Verdict natif v3 complet requis")
    rows = dict(line.split(" ", 1) for line in lines[1:7])
    options = [int(x) for x in rows["options"].split()]
    count = 6 if model == "425" else 5
    if (len(options) != count or any(o < 0 or o > 4 for o in options) or
            options[-1] not in (1, 2) or rows["staged"] != "0" or rows["fused_end"] not in ("0", "1")):
        raise ValueError("Le verdict ne retient pas une vraie D1 large FP16 : ne pas forcer la recette")
    apart = [] if rows["apart"] == "-" else [int(x) for x in rows["apart"].split()]
    if count - 2 in apart or (model == "425" and options[0] == 0):
        raise ValueError("D1 à part ou encodeur HWC4 non prouvé par cette recette")
    tuned = int(rows["tuned"])
    if len(lines) != 7 + tuned or tuned <= 0 or not math.isfinite(float(rows["trt_db"])):
        raise ValueError("Verdict tronqué/non fini")
    labels = [f"encodeur {NATIVE_OPTIONS[options[0]]}"]
    labels += [f"bloc {i} {NATIVE_OPTIONS[o]}" for i, o in enumerate(options[1:])]
    end = "fondue" if rows["fused_end"] == "1" else "à part"
    return {"options": options, "apart": apart, "staged": 0, "fused_end": int(rows["fused_end"]),
            "tuned": tuned, "trt_db": float(rows["trt_db"]),
            "route": f"1920×1088, {', '.join(labels)}, fin {end}"}


def file_for(cache, path):
    p = path.resolve()
    if p.parent != cache / "engines" or not VERDICT_NAME.fullmatch(p.name) or not p.is_file():
        raise ValueError(f"Verdict de ce cache privé requis : {p}")
    return p


def cache_guard(cache):
    if (cache.name != "kirari" or not (cache / "engines").is_dir() or
            not (cache.is_relative_to(Path("/tmp")) or cache.is_relative_to(ROOT / "build/chantier-nvidia")) or
            cache in (Path.home() / ".cache/kirari", Path.home() / ".cache/ajp")):
        raise ValueError("Cache de banc privé existant requis, jamais le cache utilisateur")


def trace_guard(path, identity, recipe, plan_hashes):
    proof = json.loads(path.read_text())
    for key in ("player_sha", "module_sha", "model_sha", "span_sha", "private_cache"):
        if proof.get(key) != identity[key]:
            raise ValueError(f"Trace réelle d'une autre identité : {key}")
    if proof.get("seed_plans") != plan_hashes:
        raise ValueError("Les plans ne sont plus ceux de la trace réelle")
    found = []
    for row in proof.get("runs", []):
        if row.get("arm") != "B":
            continue
        d = row.get("diagnostic_kernels", {})
        if (d.get("wide_hwc4_crd_count", 0) >= 30 and d.get("wide_hwc4_stock_count") == 0 and
                d.get("narrow_hwc4_stock_count", 0) == 0 and d.get("chw_d1_count", 0) == 0 and
                d.get("playback_nvtx_start_ns") is not None and
                any(recipe["route"] in line for line in row.get("route_logs", []))):
            found.append(row["tag"])
    if not found:
        raise ValueError("Pas de CRD large HWC4 réellement prouvée en lecture pour le verdict exact")
    return found


def strict_plans(log):
    current = {}
    for role, name in PLAN.findall(log):
        if role in current and current[role] != name:
            raise RuntimeError(f"Plan divergent pour {role}")
        current[role] = name
    if not current or "constructeur désactivé" not in log or "construction de aji-v3-" in log:
        raise RuntimeError("Exécution TensorRT cache-only non prouvée")
    return current


def ffprobe_color(args, path):
    p = subprocess.run([args.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,width,height,pix_fmt,color_range,color_space,color_transfer,color_primaries,time_base",
                        "-of", "json", str(path)], check=True, capture_output=True, text=True, timeout=args.timeout)
    streams = json.loads(p.stdout).get("streams", [])
    if len(streams) != 1:
        raise RuntimeError("Un seul flux vidéo FFV1 requis")
    return streams[0]


def framemd5(args, path, label):
    p = subprocess.run([args.ffmpeg, "-v", "error", "-threads", "2", "-i", str(path), "-map", "0:v:0",
                        "-an", "-sn", "-f", "framemd5", "-"], check=True, capture_output=True, text=True,
                       timeout=args.timeout)
    (args.out / f"{label}.framemd5").write_text(p.stdout)
    rows = [line for line in p.stdout.splitlines() if line and not line.startswith("#")]
    hashes = [line.rsplit(",", 1)[-1].strip() for line in rows]
    if any(not re.fullmatch(r"[a-f0-9]{32}", h) for h in hashes):
        raise RuntimeError("Ligne framemd5 invalide")
    return rows, hashes


def inspect_log(log, recipe, arm, grade, mode, model, source, output):
    start = re.search(rf"export : [^\n]*{re.escape(source.name)}[^\n]*→ [^\n]*{re.escape(output.name)}[^\n]*FFV1[^\n]*RIFE ×2", log)
    if not start:
        raise RuntimeError("Export FFV1 RIFE×2 réellement lancé non prouvé")
    finish = re.search(r"export terminé : (\d+) images, (\d+) octets", log[start.end():])
    if not finish or int(finish[1]) != 47 or int(finish[2]) <= 0:
        raise RuntimeError("Fin d'export et EOF (47 images) non confirmés")
    end = start.end() + finish.end()
    section_start = log.rfind("RIFE natif repris du verdict gardé", 0, start.start())
    if section_start < 0:
        raise RuntimeError("Verdict stock non prouvé pour le moteur d'export")
    # Inclure la garde CRD et le réglage de colle qui précèdent le dernier verdict.
    # Tous les chargements (aperçu, export, retour éventuel) doivent relire la même recette.
    routes = ROUTE.findall(log)
    if len(routes) < 2 or any(route != recipe["route"] for route, _, _ in routes):
        raise RuntimeError(f"Verdict de recette divergent ou absent : {routes}")
    if any(abs(float(measured) - recipe["trt_db"]) > .11 or
           abs(float(stored) - recipe["trt_db"]) > .051 for _, measured, stored in routes):
        raise RuntimeError("Réévaluation de la qualité du verdict non identique")
    shapes = re.findall(r"RIFE natif : (\d+) formes gardées, colle ([^\n]+)", log)
    if len(shapes) != len(routes) or any(int(n) != recipe["tuned"] or shape != "32 × 4 ou à part" for n, shape in shapes):
        raise RuntimeError("Géométrie large et formes de verdict non prouvées")
    if model == "422" and recipe["options"][0] == 0:
        hybrid = re.findall(r"RIFE Lite : encodeur hybride retenu", log[:start.start()])
        if len(hybrid) < 2:
            raise RuntimeError("Encodeur Lite HWC4 non confirmé à la réouverture export")
    gate = "RIFE D1 CRD FP16 : essai autorisé pour la colle large HWC4"
    parity = "RIFE D1 CRD FP16 : retenu après parité exacte du flot et masque"
    if arm == "A":
        if gate in log or parity in log:
            raise RuntimeError("Bras stock a activé CRD")
    else:
        if log[:start.start()].count(gate) < 2:
            raise RuntimeError("CRD non autorisée pour aperçu et export")
        if mode == "post-route" and log[:start.start()].count(parity) < 2:
            raise RuntimeError("Parité post-route CRD non acceptée pour l'export")
    section = log[section_start:end]
    if not re.search(r"RIFE fusionné chargé : 1920×1088, \d+ blocs, sortie flot et masque", section):
        raise RuntimeError("L'export ne consomme pas la voie mouvement RIFE")
    motion = re.search(r"RIFE mouvement : (\d+) passes ;", log[start.end():end])
    if not motion or int(motion[1]) <= 0:
        raise RuntimeError("Aucune interpolation RIFE réellement calculée pendant l'export")
    if not re.search(r"stabilisation temporelle light fusionnée :[^\n]*réseau à demi-taille", log[:start.start()]):
        raise RuntimeError("TemporalFix Light demi-taille non prouvé")
    if not re.search(r"SPAN FP16 natif chargé :", log[:start.start()]):
        raise RuntimeError("SPAN FP16 natif non prouvé")
    grade_line = re.search(r"export : grade HDR anime, sortie HDR10 \(pic (\d+) nits\)", section)
    if bool(grade_line) != grade or "export : grade refusé" in section:
        raise RuntimeError("État grade d'export divergent")
    return {"routes": routes, "motion_passes": int(motion[1]), "grade_log": grade_line[0] if grade_line else None,
            "export_frames": int(finish[1]), "export_bytes": int(finish[2]), "plans_used": strict_plans(log)}


def preflight(a):
    cache_guard(a.private_cache)
    va = file_for(a.private_cache, a.verdict_a)
    vb = file_for(a.private_cache, a.verdict_b or a.verdict_a)
    if (a.mode == "historical" and va == vb) or (a.mode == "post-route" and va != vb):
        raise ValueError("Historique = deux noms A/B ; post-route = un seul nom commun")
    if va.read_bytes() != vb.read_bytes():
        raise ValueError("Les recettes A/B ne sont pas strictement les mêmes")
    recipe = parse_verdict(va, a.model)
    source_hash = sha(a.source)
    if source_hash != SOURCE_SHA:
        raise ValueError("La source-coupe qualifiée n'a pas la bonne empreinte")
    source = REFERENCE.frames(a, a.source)
    if (source[0]["width"], source[0]["height"], source[0]["pix_fmt"], source[0]["time_base"], source[1]) != (
            1920, 1080, "yuv420p10le", "1/1000", SOURCE_PTS):
        raise ValueError("Format/PTS source-coupe inattendus")
    span = a.models / "onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
    rife = a.models / "rife" / ("rife_v4.25.onnx" if a.model == "425" else "rife_v4.22_lite.onnx")
    module = a.kirari.parent / "kirari_backend_tensorrt.so"
    original_plans = plans(a.private_cache)
    if not original_plans or sha(rife) != MODEL_SHA[a.model]:
        raise ValueError("Plans ou poids originaux requis")
    identity = {"player_sha": sha(a.kirari), "module_sha": sha(module), "model_sha": sha(rife), "span_sha": sha(span),
                "private_cache": str(a.private_cache), "source_sha": source_hash}
    proof_rows = trace_guard(a.trace_proof, identity, recipe, original_plans)
    return span, rife, source, recipe, identity, original_plans, verdicts(a.private_cache), proof_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kirari", "models", "source", "private-cache", "verdict-a", "trace-proof", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--verdict-b", type=Path)
    p.add_argument("--model", choices=("425", "422"), required=True)
    p.add_argument("--mode", choices=("historical", "post-route"), required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--ffprobe", default="ffprobe")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--discard-verified", action="store_true", help="Retirer uniquement les deux nouveaux FFV1 d'une paire après preuve archivée")
    p.add_argument("--validate-only", action="store_true", help="Préflight sans GPU, écriture ni création de répertoire")
    a = p.parse_args()
    for key in ("kirari", "models", "source", "private_cache", "verdict_a", "verdict_b", "trace_proof", "out"):
        if getattr(a, key) is not None:
            setattr(a, key, getattr(a, key).resolve())
    if a.out.exists() or any(x in str(a.out) for x in ",;"):
        p.error("Dossier de sortie neuf, sans virgule ni point-virgule requis")
    span, rife, source, recipe, identity, original_plans, original_verdicts, proof_rows = preflight(a)
    report = {**identity, "mode": a.mode, "recipe": recipe, "plan_sha256": original_plans,
              "verdict_sha256": original_verdicts, "trace_proof": str(a.trace_proof), "trace_rows": proof_rows,
              "trace_sha256": sha(a.trace_proof), "pairs": {}}
    if a.validate_only:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    a.out.mkdir(parents=True)
    required_mib = 250 if a.discard_verified else 500
    if shutil.disk_usage(a.out).free < required_mib * 1024**2:
        raise RuntimeError(f"Moins de {required_mib} Mio libres pour les exports")
    used = None
    with essai_exclusif(), physical_gpu():
        for grade in (False, True):
            key = "hdr" if grade else "sdr"
            pair = {"grade": grade, "arms": {}}
            report["pairs"][key] = pair
            if shutil.disk_usage(a.out).free < 250 * 1024**2:
                raise RuntimeError("Moins de 250 Mio libres pour la paire suivante")
            for arm in ("A", "B"):
                idle()
                if plans(a.private_cache) != original_plans or verdicts(a.private_cache) != original_verdicts:
                    raise RuntimeError("Cache de plans/verdicts modifié avant export")
                label = f"{key}-{arm}"
                base, output, settings = a.out / label, a.out / f"{label}.mkv", a.out / f"reglages-{label}"
                combine.configure(settings, "cuda-natif", grade=grade)
                with (settings / "play.toml").open("a") as f:
                    f.write('\n[updates]\nmode = "never"\n')
                env = player_environment(a.out)
                env["XDG_CACHE_HOME"] = str(a.private_cache.parent)
                env["SDL_VIDEODRIVER"] = "wayland"
                env.pop("KIRARI_AB_RIFE_D1_CRD", None)
                if arm == "B":
                    env["KIRARI_AB_RIFE_D1_CRD"] = a.model
                elif a.mode == "post-route":
                    env["KIRARI_AB_RIFE_D1_CRD"] = "0"
                cmd = [str(a.kirari), "play", str(a.source), "--debug", "--mute", "--no-resume",
                       "--window=1280x720", "--present=open", "--seconds=1", "--work-height=1080",
                       f"--model={span}", "--rife=2", "--motion=rife", f"--rife-model={rife}",
                       f"--data-dir={settings}", f"--stats={base}.tsv", f"--bench-out={base}.toml",
                       "--span-native", "--trt-cache-only", "--no-scene-map", f"--keys=0.5:export-lossless={output}"]
                if not grade:
                    cmd.append("--sdr")
                Path(f"{base}.command.json").write_text(json.dumps({"argv": cmd, "crd": env.get("KIRARI_AB_RIFE_D1_CRD", "")}, indent=2))
                run(cmd, Path(f"{base}.log"), a.timeout, env)
                idle(grace=5.)
                if plans(a.private_cache) != original_plans or verdicts(a.private_cache) != original_verdicts:
                    raise RuntimeError("Nouveau plan ou verdict recalculé : mesure refusée")
                log = Path(f"{base}.log").read_text(errors="replace")
                proof = inspect_log(log, recipe, arm, grade, a.mode, a.model, a.source, output)
                if used is not None and proof["plans_used"] != used:
                    raise RuntimeError("Plans réellement utilisés différents")
                used = proof["plans_used"]
                fmt, pts = REFERENCE.frames(a, output)
                color = ffprobe_color(a, output)
                fd, hashes = framemd5(a, output, label)
                cadence = REFERENCE.cadence(source, (fmt, pts))
                expected_color = {"color_range": "tv", "color_space": "bt2020nc" if grade else "bt709",
                                  "color_transfer": "smpte2084" if grade else "bt709", "color_primaries": "bt2020" if grade else "bt709"}
                eof = Fraction(pts[-1]) * Fraction(fmt["time_base"]) == Fraction(SOURCE_PTS[-1], 1000)
                cut = 23
                if (not cadence["valid"] or len(hashes) != 47 or not eof or hashes[cut] not in (hashes[cut-1], hashes[cut+1]) or
                        (fmt["width"], fmt["height"], fmt["pix_fmt"]) != (3840, 2160, "yuv420p10le") or
                        any(color.get(k) != v for k, v in expected_color.items())):
                    raise RuntimeError(f"FFV1 format/couleur/PTS/coupe/EOF invalides pour {label}")
                row = {"format": fmt, "color": color, "pts": pts, "cadence": cadence, "eof": eof, "cut_repeat": True,
                       "decoded_md5": hashes, "decoded_rows": fd, "file_sha256": sha(output), **proof}
                pair["arms"][arm] = row
                (a.out / "rapport.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
            left, right = pair["arms"]["A"], pair["arms"]["B"]
            exact = all(left[k] == right[k] for k in ("format", "color", "pts", "decoded_md5", "decoded_rows", "motion_passes"))
            pair["bit_exact"] = exact
            (a.out / "rapport.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
            if not exact:
                raise RuntimeError(f"Export {key} A/B non bit-identique ; conserver les deux fichiers")
            if a.discard_verified:
                # Dossier neuf, noms résolus strictement ; jamais de suppression des témoins/caches.
                for arm in ("A", "B"):
                    (a.out / f"{key}-{arm}.mkv").unlink()
                pair["exports_discarded_after_verification"] = True
                (a.out / "rapport.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({"passes": {name: case["bit_exact"] for name, case in report["pairs"].items()},
                      "report": str(a.out / "rapport.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
