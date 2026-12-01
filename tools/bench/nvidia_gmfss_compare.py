"""Lot 4 : GMFSS Union demi-flot 1080p ×2, plans existants RTX 4070 Ti / TRT 11.3 / CUDA 13.5.

prepare ne touche qu'un profil neuf et ne lance ni lecteur ni GPU. run effectue ABBA sous le verrou commun,
en cache seul ; seule la voie GMFSS change, même backend CUDA, SPAN Balanced et TemporalFix Light demi-taille.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/bench/zml"))
from lecture import configuration, player_environment, run as play  # noqa: E402
from serie import essai_exclusif  # noqa: E402
from nvidia_ablation_e2e import presentation_evidence, compare_runs  # noqa: E402

MODELS = {
    "rife/gmfss_fortuna_union_s05_pair.onnx": "7b8e76826304da62aaefd58fb6c9ae205bda0b6c1db67598ec8ff8fe72c921a6",
    "rife/gmfss_fortuna_union_fusion.onnx": "8b50ad681f7c32ece405bd6a950f2e509931b0acc62f0064ef8efaa0b988e4b3",
    "rife/gmfss_fortuna_union_pair.onnx": "8a156ed4745a0bab614bb98eb7e9a55d0ab8b3cd745be9d996ec0f06f0bd7272",
    "rife/rife_v4.25.onnx": "de0fb71ae50fe082eb3903fd5cf752063dea5e9fd61e8bbf3c4577e11b877c9c",
    "onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx": "b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c",
    "temporalfix/temporalfix_s1_v1.1_op18_fp16.onnx": "90deed0d4b672c918e112a760107455a9a1689db22b5b45311b23953ab3dd35f",
}
SPAN = next(name for name in MODELS if name.startswith("onnx/"))
SPAN_PACKAGE = Path(SPAN).stem + "-fp16c-b308e93c3dda3c4f.span8"
GMFSS_MANIFESTS = (
    "gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62-natif1-576x960-3a97c5c7739732c7.gmfsspair",
    "gmfss_fortuna_union_fusion-1920x1152-t2-8b50ad681f7c32ec-natif1-576x960-76b14e6b8fc49cc1.gmfssfused",
)
# Clés locales recalculées avec prepare::plan_build, CUDA runtime 13050 et le UUID de la campagne ;
# ne pas remplacer par les plans homonymes construits avec une autre version du runtime.
GMFSS_KEYS = {
    "pair": "6910bf1398905ddb6404817d13bf94044d8e78d0e075d5ed44fb4f5c85c6ca08",
    "flow": "1206ef13cc5cc919969421f474a893b0a32d9b8ebd43a54b71bc79391ccdfe89",
    "fusion": "ecc934ab9fe847ecc2d89740bcbc1cb238a4e856d2772485258406d199a06c0a",
    "ifnet": "bea66ef426e24207fd455f76e64fa71106a5208b505e3b366d6a793c2da6c967",
}
TFIX_KEYS = (
    "932594db5e810fc3f2d4b25086ae24980a5e626e8585c02fa38ee4ee208b4930",
    "622795382c8fcc811d2b63b7a0edc67ec4c97dd718393716f81eb5b983df3af3",
    "084095aa76f6064a5a4b7887ffb6873ed48cc6dea6cc8ae103c1925d8522e45c",
    "effed34c0b584767e19536f7e63a0387296b67135f98f3dce7bc649815191aea",
    "fca226eef13900eb79d197281067dc6e907ce371027ddbbcd37c96cc733ccd54",
)
COUNTS = re.compile(r"GMFSS union : (\d+) paires, (\d+) fusions, (\d+) passes de RIFE entre clés, (\d+) paires fortes laissées à RIFE en retard, (\d+) clés sous le seuil, (\d+) clés de plus sur les grands mouvements, (\d+) paires en avance dont (\d+) reprises et (\d+) sans clé, (\d+) clés composées, (\d+) paires par la caméra \((\d+) images\)")
COUNT_NAMES = ("pairs", "fusions", "rife", "behind", "below", "extra", "ahead", "ahead_reused",
               "ahead_wasted", "composed", "camera_pairs", "camera_images")
TARGET_FPS = 48000 / 1001
PLAN_SCHEMA = 2


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_out(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def regular(path):
    if not path.is_file() or path.is_symlink() or not path.stat().st_size:
        raise ValueError(f"fichier absent, vide ou lié : {path}")
    return path


def copy_engine(source, destination, key):
    file = regular(source / f"aji-v3-{key}.engine")
    receipt = regular(Path(str(file) + ".sha256"))
    fields = receipt.read_text(encoding="ascii").split()
    digest = sha(file)
    if len(fields) != 3 or digest != fields[0] or file.stat().st_size != int(fields[1]):
        raise ValueError(f"plan local différent de son reçu : {file}")
    for path in (file, receipt, regular(Path(str(file) + ".layers.json")), regular(Path(str(file) + ".build.log"))):
        shutil.copy2(path, destination / path.name)
    if sha(destination / file.name) != digest:
        raise ValueError(f"copie de plan modifiée : {file}")
    return {"sha256": digest, "size": file.stat().st_size, "source": str(file)}


def copy_gmfss_derived(source, destination):
    result = {}
    for name in GMFSS_MANIFESTS:
        manifest = regular(source / name)
        lines = manifest.read_text(encoding="utf-8").splitlines()
        pieces = [line.split(" ", 1)[1] for line in lines if line.startswith("piece ")]
        sizes = next(line.split()[1:] for line in lines if line.startswith("sizes "))
        digests = next(line.split()[1:] for line in lines if line.startswith("digests "))
        if len(pieces) != 2 or len(sizes) != 2 or len(digests) != 2 or "size 576 960" not in lines:
            raise ValueError(f"manifeste de découpe hors forme : {name}")
        for piece, size, digest in zip(pieces, sizes, digests, strict=True):
            if Path(piece).name != piece or not piece.endswith(".onnx"):
                raise ValueError(f"nom dérivé invalide : {piece}")
            model = regular(source / piece)
            if model.stat().st_size != int(size) or sha(model) != digest:
                raise ValueError(f"dérivé GMFSS différent de son manifeste : {piece}")
            shutil.copy2(model, destination / piece)
            result[piece] = digest
        shutil.copy2(manifest, destination / name)
        result[name] = sha(manifest)
    return result


def configure(folder, temporal, grade=False):
    configuration(folder, "cuda")
    path = folder / "play.toml"
    text = path.read_text(encoding="utf-8")
    text = text.replace('span_precision = "balanced"', 'span_precision = "balanced"\n'
                        f'temporal_fix = "{"light" if temporal else "off"}"\ntemporal_fix_full = false')
    text = text.replace('smooth_motion = false', 'smooth_motion = false\nspan_order = "after"\n'
                        'gmfss_half_flow = true\ngmfss_every_instant = true\ngmfss_light = false\n'
                        'gmfss_compose = false\ngmfss_middle = false\nmotion_720p = false\n'
                        'motion_precision = "balanced"')
    if grade:
        text = text.replace('[grade]\nenabled = false', '[grade]\nenabled = true')
    text += '\n[experimental]\ngmflow_fast = false\n\n[updates]\nmode = "never"\n'
    path.write_text(text, encoding="utf-8")


def plan_options(args):
    return {"schema": PLAN_SCHEMA, "start": args.start, "seconds": args.seconds,
            "present": args.present, "window": args.window, "temporal": not args.without_temporal,
            "dense_span": args.dense_span, "grade": args.grade, "system_hdr": args.system_hdr,
            "scene_map": args.scene_map, "motion_factor": 2, "target_fps": TARGET_FPS}


def validate_plan_options(manifest):
    if manifest.get("schema") != PLAN_SCHEMA or any(type(manifest.get(key)) is not bool for key in
            ("temporal", "dense_span", "grade", "system_hdr", "scene_map")):
        raise ValueError("plan GMFSS sans identité des options SDR/HDR/grade/carte : refaire prepare")
    if (type(manifest.get('motion_factor')) is not int or manifest['motion_factor'] != 2 or manifest.get("target_fps") != TARGET_FPS or
            manifest.get("present") not in ("auto", "wayland")):
        raise ValueError("plan GMFSS hors recette ×2 ou niveau Wayland demandé")
    if not all(type(manifest.get(key)) in (int, float) and math.isfinite(manifest[key]) for key in ("start", "seconds")) or (
            manifest["start"] < 0 or manifest["seconds"] <= 0):
        raise ValueError("fenêtre média du plan invalide")
    if 'window' not in manifest or (manifest['window'] is not None and (not isinstance(manifest['window'], str) or
            not re.fullmatch(r'[1-9]\d*x[1-9]\d*', manifest['window']))):
        raise ValueError('fenêtre écran du plan invalide')


def prepare(args):
    out, models, video, binary = (p.resolve() for p in (args.out, args.models, args.video, args.kirari))
    gmfss, baseline = args.gmfss_cache.resolve(), args.baseline_cache.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"profil de banc non vide : {out}")
    out.mkdir(parents=True, exist_ok=True)
    for name, digest in MODELS.items():
        if not args.without_temporal or not name.startswith("temporalfix/"):
            if sha(regular(models / name)) != digest:
                raise ValueError(f"modèle différent de la campagne : {name}")
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                       "-show_entries", "stream=width,height,avg_frame_rate,pix_fmt,color_space,color_range,color_transfer:format=duration",
                       "-of", "json", str(video)], text=True))
    stream = info["streams"][0]
    if (stream["width"], stream["height"], stream["avg_frame_rate"]) != (1920, 1080, "24000/1001"):
        raise ValueError("le lot 4 initial demande une source 1920×1080 à 24000/1001 exacte")
    if float(info["format"]["duration"]) < args.start + args.seconds + 0.25:
        raise ValueError("l'extrait finirait avant la fin du passage demandé")
    cache = out / "profil/.cache/kirari"
    engines, derived = cache / "engines", cache / "modeles"
    engines.mkdir(parents=True)
    derived.mkdir()
    plans = {f"aji-v3-{key}.engine": copy_engine(gmfss / "engines", engines, key) for key in GMFSS_KEYS.values()}
    derivatives = copy_gmfss_derived(gmfss / "modeles", derived)
    package = regular(baseline / "modeles" / SPAN_PACKAGE)
    shutil.copy2(package, derived / package.name)
    derivatives[package.name] = sha(package)
    if not args.without_temporal:
        for key in TFIX_KEYS:
            plans[f"aji-v3-{key}.engine"] = copy_engine(baseline / "engines", engines, key)
        for path in (baseline / "modeles").glob("temporalfix_s1_v1.1_op18_fp16-*"):
            shutil.copy2(regular(path), derived / path.name)
            derivatives[path.name] = sha(path)
    manifest = {"binary": str(binary), "binary_sha256": sha(regular(binary)),
                "tensorrt_module_sha256": sha((binary.parent / "kirari_backend_tensorrt.so").resolve()),
                "video": str(video), "video_sha256": sha(video), "ffprobe": info,
                "models": str(models), "source_sha256": {name: digest for name, digest in MODELS.items()
                                                             if not args.without_temporal or not name.startswith("temporalfix/")},
                "plans": plans, "derived_sha256": derivatives, **plan_options(args)}
    json_out(out / "plan.json", manifest)
    print(f"Profil prêt sans GPU : {cache} ; {len(plans)} plans identifiés, {len(derivatives)} dérivés")


def order(phase, rounds, warmup):
    a, b = ("native", "whole") if phase == "paths" else ("native", "no-reuse")
    return ([a, b] if warmup else []) + [a, b, b, a] * rounds


def output_evidence(log, grade, system_hdr, scene_map):
    errors = []
    outputs = re.findall(r'(?:HDR10 output \(PQ BT\.2020\)|sortie HDR10 \(PQ BT\.2020\)|SDR output|sortie SDR)[^\n]*', log)
    outputs = [s.replace('sortie HDR10', 'HDR10 output').replace('sortie SDR', 'SDR output')
               .replace('étalonnage indisponible', 'grade unavailable').replace('étalonnage sans effet : source HDR', 'grade off: HDR source')
               .replace('étalonnage', 'grade') for s in outputs]
    expected_prefix = 'HDR10 output' if system_hdr else 'SDR output'
    if not outputs or any(not s.startswith(expected_prefix) for s in outputs):
        errors.append("sortie HDR10/SDR réellement journalisée non conforme (pas de repli SDR accepté en HDR)")
    if not outputs or any(((' · grade' in s) != grade) or 'grade unavailable' in s or 'grade off:' in s for s in outputs):
        errors.append("grade réellement actif/inactif non conforme")
    scene_off = 'sans --scene-map, pas de carte de la scène' in log
    scene_on = bool(re.search(r'carte de la scène : [1-9]\d* paires lancées', log))
    if (scene_map and (scene_off or not scene_on)) or (not scene_map and (not scene_off or scene_on)):
        errors.append("état réel de la carte NVOF non confirmé")
    return {"outputs": sorted(set(outputs)), "grade_requested": grade, "hdr_requested": system_hdr,
            "scene_off_log": scene_off, "scene_on_log": scene_on}, errors


def assess(variant, log, reading, temporal, grade=False, system_hdr=False, scene_map=False):
    invalid = []
    if reading.get("engine", "").lower() != "cuda" or reading.get("span_variant") != "FP16 native":
        invalid.append("backend commun CUDA / SPAN FP16 natif non confirmé")
    if reading.get("work_height") != 1080 or "4070 Ti" not in reading.get("gpu", "") or not reading.get("driver"):
        invalid.append("taille ou GPU inattendu")
    if "GMFSS union : à chaque instant en 1920x1080" not in log or "gmfss_fortuna_union_s05_pair-1920x1152" not in log:
        invalid.append("GMFSS seul demi-flot 1080p non confirmé")
    tfix = re.findall(r"stabilisation temporelle light fusionnée :[^\n]*réseau à demi-taille", log)
    if temporal and not tfix:
        invalid.append("TemporalFix demi-taille non confirmé")
    if any(token in log for token in ("construction de aji-v3-", "GMFSS union refusé", "RIFE à la place", "lecture sans elle")):
        invalid.append("construction inattendue ou repli de recette")
    matches = COUNTS.findall(log)
    counts = dict(zip(COUNT_NAMES, map(int, matches[-1]), strict=True)) if matches else {}
    if not counts or not counts["pairs"] or not counts["fusions"] or any(counts[name] for name in
            ("rife", "behind", "extra", "composed", "camera_pairs", "camera_images")):
        invalid.append("compteurs GMFSS seul absents ou recette différente")
    factors = re.findall(r'GMFSS union ×([\d.]+) : (\d+) paires, (\d+) interpolées', log)
    if not factors or any(float(f) != 2 or int(n) <= 0 for f, _, n in factors):
        invalid.append('facteur GMFSS ×2 réellement pratiqué non confirmé')
    stages = reading.get("gpu_stage", [])
    names = {stage["name"]: stage for stage in stages if stage["count"] > 0}
    if not temporal and (tfix or any('TemporalFix' in n for n in names)):
        invalid.append("TemporalFix actif malgré recette explicitement off")
    native_pair = [name for name in names if name.startswith("GMFSS paire native")]
    native_fusion = [name for name in names if name.startswith("GMFSS fusion native")]
    feature_reuse = sum(names[name]["count"] for name in native_pair if "A reprise" in name)
    gmflow = "sans découpe" if variant == "whole" else "inconnu"
    if variant == "whole":
        if native_pair or native_fusion or "GMFSS natif retenu" in log or not all(name in names for name in
                ("moteur 6×1152×1920", "moteur 3×576×960")):
            invalid.append("paire/fusion TensorRT entières non confirmées")
    else:
        if not native_pair or not native_fusion or not all(f"GMFSS natif retenu pour la {unit}" in log for unit in ("paire", "fusion")):
            invalid.append("garde natif : paire/fusion non retenue, ne pas appeler cet essai natif")
        if "GMFlow natif retenu" in log:
            gmflow = "CUDA"
        elif re.search(r"GMFlow natif (?:écarté|refusé)[^\n]*flot TensorRT", log):
            gmflow = "TensorRT"
        else:
            invalid.append("verdict GMFlow absent")
        if (variant == "native" and not feature_reuse) or (variant == "no-reuse" and feature_reuse):
            invalid.append("ablation FeatureNet non matérialisée")
    routes = [line for line in log.splitlines() if re.search(r"GMFSS natif|GMFlow natif|GMFlow rapide", line)]
    relevant = {name: stage for name, stage in names.items() if (name.startswith("GMFSS paire") or name.startswith("GMFSS fusion") or
                "GMFSS" in name or name in ("moteur 6×1152×1920", "moteur 3×576×960", "rôle interpolation", "rôle agrandissement"))}
    output, output_errors = output_evidence(log, grade, system_hdr, scene_map)
    invalid += output_errors
    # Les routes GMFSS diffèrent précisément par ablation ; l'identité commune exclut ces étapes.
    signature = [reading.get(k) for k in ('engine', 'gpu', 'driver', 'work_height', 'span_variant')]
    signature += [sorted(set(tfix)), sorted(set(re.findall(r'SPAN FP16 natif chargé : ([^\n]+)', log))),
                  sorted(set(re.findall(r'SPAN FP16 : Winograd vertical (retenu|écarté)', log))),
                  output]
    return {"validation": invalid, "gmfss": counts, "gmflow": gmflow, "feature_reuse": feature_reuse,
            "gmfss_stages": relevant, "routes": routes, "recipe_signature": signature, "output_evidence": output}


def play_command(binary, video, models, base, settings, manifest, variant):
    validate_plan_options(manifest)
    command = [str(binary), "play", str(video), "--debug", "--mute", "--no-resume",
               "--motion=gmfss", "--rife=2", "--work-height=1080", f"--model={models / SPAN}",
               f"--rife-model={models / 'rife/rife_v4.25.onnx'}", f"--gmfss-dir={models / 'rife'}",
               f"--present={manifest['present']}", f"--start={manifest['start']}",
               f"--seconds={manifest['seconds']}", f"--data-dir={settings}", f"--stats={base}.tsv",
               f"--bench-out={base}.toml", "--trt-cache-only", "--span-native",
               "--no-gmfss-native" if variant == "whole" else "--gmfss-native",
               "--no-gmfss-feature-reuse" if variant == "no-reuse" else "--gmfss-feature-reuse"]
    command.append("--scene-map" if manifest["scene_map"] else "--no-scene-map")
    if not manifest["system_hdr"]:
        command.append("--sdr")
    command.append(f"--window={manifest['window']}" if manifest["window"] else "--fullscreen")
    if manifest["dense_span"]:
        command.extend(("--no-span-reuse", "--no-span-tiles"))
    return command


def presentation_for_pass(base, reading, log, manifest):
    shown = presentation_evidence(base)
    errors = shown['validation']
    if abs(shown['first_pts_us'] - manifest['start'] * 1e6) > 100_000 or abs(
            shown['media_span_us'] - manifest['seconds'] * 1e6) > 250_000:
        errors.append('fenêtre média réellement jouée différente de la demande')
    if abs(reading.get('new_frames', -999) - shown['fresh']) > 2:
        errors.append('compteur d’images neuves TOML incompatible avec les PTS')
    if any(k not in reading or reading[k] != shown[k] for k in ('dropped', 'missing')):
        errors.append('compteurs pertes/manques incompatibles avec les PTS')
    hz = re.findall(r'([\d.]+) Hz mesurés', log)
    if (not hz or not re.search(r'présentation : niveau wayland(?:[, (]|$)', log) or shown['screen_hz'] is None or
            abs(float(hz[-1]) - shown['screen_hz']) > .5):
        errors.append('niveau Wayland ou fréquence physique non confirmés')
    if shown['coverage'] > 0 and shown['feedback'] < 2:
        errors.append('retours datés insuffisants')
    shown['feedback_coverage'] = shown['coverage']
    shown['presentation_span_us'] = shown['host_span_us']
    shown['fresh_fps'] = (shown['fresh']-1)*1e6/shown['host_span_us'] if shown['host_span_us'] > 0 else None
    shown['levels'] = 'wayland' if not any('niveau Wayland' in e for e in errors) else 'non confirmé'
    return shown


def compare_passes(a, b):
    result = compare_runs(a, b)
    ap, bp = a.get('presentation', {}), b.get('presentation', {})
    if ap.get('screen_hz') is None or bp.get('screen_hz') is None or abs(ap['screen_hz'] - bp['screen_hz']) > .5:
        result['validation'].append('mode écran différent entre passages')
    if a.get('variant') in ('native', 'no-reuse') and b.get('variant') in ('native', 'no-reuse') and a.get('gmflow') != b.get('gmflow'):
        result['validation'].append('route GMFlow changée entre passages natifs')
    return result


def paths_ready(path, plan_sha):
    prior = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(prior, list):
        return False
    measured = [item for item in prior if not item.get('warmup')]
    return (len(measured) >= 4 and [item.get('variant') for item in measured] == order('paths', len(measured)//4, False) and
            all(item.get('plan_sha256') == plan_sha and item.get('validation') == [] for item in prior))


@contextmanager
def gpu_telemetry(path, enabled):
    if not enabled:
        yield
        return
    with path.open("wb") as stream:
        proc = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,uuid,temperature.gpu,power.draw,clocks.sm,memory.used",
                                 "--format=csv", "--loop-ms=500"], stdout=stream, stderr=subprocess.STDOUT)
        try:
            yield
        finally:
            proc.terminate()
            proc.wait(timeout=5)


def run(args):
    out = args.out.resolve()
    planfile = out / "plan.json"
    manifest = json.loads(planfile.read_text(encoding="utf-8"))
    validate_plan_options(manifest)
    plan_sha = sha(planfile)
    binary, video, models = map(Path, (manifest["binary"], manifest["video"], manifest["models"]))
    if sha(binary) != manifest["binary_sha256"] or sha(video) != manifest["video_sha256"] or sha((binary.parent / "kirari_backend_tensorrt.so").resolve()) != manifest["tensorrt_module_sha256"]:
        raise ValueError("binaire, module ou source vidéo changé depuis la préparation")
    for name, digest in manifest["source_sha256"].items():
        if sha(models / name) != digest:
            raise ValueError(f"modèle source changé : {name}")
    cache = out / "profil/.cache/kirari/engines"
    derived = cache.parent / 'modeles'
    for name, receipt in manifest["plans"].items():
        if sha(cache / name) != receipt["sha256"]:
            raise ValueError(f"plan cache modifié : {name}")
    for name, digest in manifest['derived_sha256'].items():
        if sha(derived / name) != digest:
            raise ValueError(f'dérivé cache modifié : {name}')
    resultfile = out / f"resultats-{args.phase}.json"
    if resultfile.exists():
        raise ValueError(f"phase déjà commencée : {resultfile}")
    if args.phase == "reuse" and (not (out / "resultats-paths.json").exists() or
                                   not paths_ready(out / "resultats-paths.json", plan_sha)):
        raise ValueError("comparer d'abord les voies entière et native (phase paths valide pour le même plan)")
    env = player_environment(out)
    env['SDL_VIDEODRIVER'] = 'wayland'
    result = []
    with essai_exclusif():
        for i, variant in enumerate(order(args.phase, args.rounds, not args.no_warmup)):
            warm = i < 2 and not args.no_warmup
            tag = f"{args.phase}-{i+1:02d}-{variant}"
            base, settings = out / tag, out / f"reglages-{tag}"
            configure(settings, manifest["temporal"], manifest['grade'])
            command = play_command(binary, video, models, base, settings, manifest, variant)
            json_out(Path(f"{base}.command.json"), command)
            print(tag, "chauffe" if warm else "mesure", flush=True)
            try:
                with gpu_telemetry(Path(f"{base}.gpu.csv"), args.telemetry):
                    play(command, Path(f"{base}.log"), args.timeout, env)
                with Path(f"{base}.toml").open("rb") as stream:
                    reading = tomllib.load(stream)
                log = Path(f'{base}.log').read_text(encoding='utf-8', errors='replace')
                item = {**reading, **assess(variant, log, reading, manifest['temporal'], manifest['grade'],
                                            manifest['system_hdr'], manifest['scene_map'])}
                item['presentation'] = presentation_for_pass(base, reading, log, manifest)
                item['validation'] += item['presentation']['validation']
                item['comparisons'] = []
                if not warm:
                    for previous in result:
                        if not previous['warmup'] and not previous['validation']:
                            comparison = compare_passes(previous, item)
                            comparison['against'] = previous['tag']
                            item['comparisons'].append(comparison)
                            item['validation'] += comparison['validation']
                visible = item['presentation']['visible_fps']
                item['deadline_pass'] = (None if item['validation'] else visible is not None and
                                         visible >= 0.98 * manifest['target_fps'] and
                                         item['presentation']['missing'] == 0 and item['presentation']['dropped'] == 0)
            except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
                item = {"validation": [str(error)], 'deadline_pass': None}
            item.update(tag=tag, variant=variant, warmup=warm, plan_sha256=plan_sha)
            result.append(item)
            json_out(resultfile, result)
            visible = {key: value for key, value in item.get('presentation', {}).items() if key != 'confirmed_pts'}
            print(" ", item.get("gmfss", {}), visible, item["validation"], flush=True)
            if item['validation']:
                break
    for name, receipt in manifest["plans"].items():
        if sha(cache / name) != receipt["sha256"]:
            raise ValueError(f"plan cache changé durant le banc : {name}")
    for name, digest in manifest['derived_sha256'].items():
        if sha(derived / name) != digest:
            raise ValueError(f'dérivé cache changé durant le banc : {name}')
    if sha(planfile) != plan_sha:
        raise ValueError('identité du plan changée durant le banc')
    return int(any(item['validation'] for item in result) or len(result) != len(order(args.phase, args.rounds, not args.no_warmup)))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    setup = commands.add_parser("prepare")
    for name in ("kirari", "models", "video", "baseline-cache"):
        setup.add_argument("--" + name, type=Path, required=True)
    setup.add_argument("--gmfss-cache", type=Path, default=Path.home() / ".cache/kirari")
    setup.add_argument("--seconds", type=float, default=6.0)
    setup.add_argument("--start", type=float, default=0.0)
    setup.add_argument("--present", default="wayland", choices=("auto", "wayland", "wait", "open"))
    setup.add_argument("--window")
    setup.add_argument("--without-temporal", action="store_true")
    setup.add_argument("--dense-span", action="store_true")
    setup.add_argument('--grade', action='store_true', help='grade actif pour les deux variantes')
    setup.add_argument('--system-hdr', action='store_true', help='sortie système HDR10 exigée, pas de repli SDR')
    setup.add_argument('--scene-map', action='store_true', help='carte NVOF explicite, toujours sans substitution GMFSS')
    setup.set_defaults(action=prepare)
    bench = commands.add_parser("run")
    bench.add_argument("--phase", choices=("paths", "reuse"), required=True)
    bench.add_argument("--rounds", type=int, default=1)
    bench.add_argument("--no-warmup", action="store_true")
    bench.add_argument("--telemetry", action="store_true")
    bench.add_argument("--timeout", type=int, default=1200)
    bench.set_defaults(action=run)
    for command in (setup, bench):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == prepare:
        if args.present not in ('wayland', 'auto'):
            parser.error('retours réels Wayland nécessaires au banc (wait/open ne suffisent pas)')
        if not math.isfinite(args.start) or not math.isfinite(args.seconds) or args.start < 0 or args.seconds <= 0:
            parser.error('fenêtre média positive finie requise')
        if args.window and not re.fullmatch(r'[1-9]\d*x[1-9]\d*', args.window):
            parser.error('--window doit être WxH avec dimensions entières positives')
    elif args.rounds < 1 or args.timeout <= 0:
        parser.error('au moins un ABBA et délai positif requis')
    return args


def main():
    args = parse_args()
    try:
        return args.action(args) or 0
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"banc GMFSS interrompu : {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
