#!/usr/bin/env python3
"""Rejoue le paquet RC11 exact ×4 HDR avec une copie du profil de lecture."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "reports/portabilite-kirari-20261130/portable-full-export-v1"))
import run_reader_fixed_x4 as fixed


UPGRADE = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
ARCHIVE = UPGRADE / "rc11-published-linux-smoke-20261130"
OLD_LONG = UPGRADE / "rc11-public-rife425-hdr-long-v1"
ASSETS = UPGRADE / "portable-full-export-v1/rc11-assets"
SOURCE_CACHE = UPGRADE / "portable-full-export-v1/nvidia/profil/.cache/kirari"
PUBLIC_APP = UPGRADE / "tfix-vulkan-public-libs-v1/public-off/kirari"
PUBLIC_APP_SHA = "4b8b3190b4d60134440d11df6c1a6b84ba711480ca7cd469db6a5165e694add2"
MODULE_SHA = "ee5e29eed0c78935472e545ee270247c9a856b1e81f2a8f7bd85d435c288672e"
GPU = "GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31"
DRIVER = "620.73.04"
SECONDARY_LOCK = ROOT / "build/chantier-nvidia/rtx.lock"
PROFILE_RECIPE = {
    ("grade", "enabled"): True,
    ("hdr", "output"): "on",
    ("image", "temporal_fix"): "off",
    ("interpolation", "auto"): False,
    ("interpolation", "rife"): 4,
    ("interpolation", "factor"): 0,
    ("stats", "fps"): True,
    ("updates", "mode"): "never",
}

require = fixed.require
sha = fixed.p.sha
dump = fixed.common.dump


def load(path):
    return json.loads(path.read_text())


def hash_paths(paths):
    return {path.name: sha(path) for path in sorted(paths)}


def prepare(out, user):
    """Vérifie les identités avant de copier un profil isolé. Aucun accès GPU."""
    data = user / "play.toml"
    original = data.read_text()
    base = tomllib.loads(original)
    require(base["grade"]["grade_before_warp"] and base["image"]["upscale"],
            "Le profil utilisateur n'emploie plus le grade avant warp avec SPAN")
    prior = load(OLD_LONG / "hdr1080.command.json")
    identities = load(ARCHIVE / "asset-inventory.json")
    source = Path(prior["argv"][2])
    require(sha(source) == prior["source_sha256"], "Source vidéo différente")
    model_paths = []
    for arg in prior["argv"]:
        if arg.startswith(("--model=", "--rife-model=")):
            path = Path(arg.split("=", 1)[1])
            relative = path.relative_to("/dev/shm/kirari-rc11-published.mxqODU/app/kirari-linux-x64")
            model_paths.append(ASSETS / relative)
    span, rife = model_paths
    require(span.name == base["image"]["model"] and rife.name == "rife_v4.25.onnx",
            "Poids SPAN et RIFE différents du profil attendu")
    for path in model_paths:
        require(sha(path) == identities["models"][path.name],
                "Poids publiés différents")
    module_dir = user / "backends/tensorrt/11.5.0.63"
    module = module_dir / "kirari_backend_tensorrt.so"
    require(sha(PUBLIC_APP) == PUBLIC_APP_SHA and sha(module) == MODULE_SHA,
            "Lecteur ou moteur RC11 différent de l'archive publiée")
    require(all(sha(module_dir / n) == h for n, h in identities["vendor"].items()),
            "Bibliothèques NVIDIA différentes de l'archive publiée")
    exact_plans = hash_paths((SOURCE_CACHE / "engines").glob("*.engine"))
    require(exact_plans == prior["plans"] == load(OLD_LONG / "hdr1080.result.json")["plans"]
            and len(exact_plans) == 11, "Le cache source ne contient pas les onze plans publiés vérifiés")
    lut_name = base["grade"]["look"]
    require(lut_name and Path(lut_name).name == lut_name, "LUT utilisateur inattendue")
    lut = user / "luts" / lut_name
    require(lut.is_file(), "LUT utilisateur absente")
    source_evidence, _ = fixed.source_grid(source)

    out.mkdir(mode=0o700)
    stage = out / "stage"
    stage.mkdir()
    shutil.copy2(PUBLIC_APP, stage / "kirari")
    (stage / module.name).symlink_to(module.resolve())
    for name in ("lib", "fonts", "luts", "models", "engines.lock", "kirari.png"):
        (stage / name).symlink_to((ASSETS / name).resolve())
    profile = out / "profile"
    settings = profile / "settings"
    settings.mkdir(parents=True)
    shared = profile / "data/kirari"
    for name in ("data", "config", "cache", "state", "tmp"):
        (profile / name).mkdir()
    shared.mkdir()
    (shared / "luts").mkdir()
    shutil.copy2(lut, shared / "luts" / lut_name)
    (settings / "luts").symlink_to((shared / "luts").resolve())
    cache = profile / "cache/kirari"
    cache.mkdir()
    for name in ("engines", "modeles", "shaders.cache"):
        origin = SOURCE_CACHE / name
        if origin.is_dir():
            shutil.copytree(origin, cache / name)
        else:
            shutil.copy2(origin, cache / name)
    require(hash_paths((cache / "engines").glob("*.engine")) == exact_plans,
            "Les plans de la copie privée ne correspondent pas au cache source")
    source_settings = UPGRADE / "portable-full-export-v1/nvidia/settings/settings.toml"
    shutil.copy2(source_settings, settings / "settings.toml")
    changes = {**PROFILE_RECIPE, ("engines", "install_dir"): str(settings / "moteurs")}
    current = original
    for (table, key), value in changes.items():
        current = fixed.reader.setting(current, table, key, json.dumps(value, ensure_ascii=False))
        base.setdefault(table, {})[key] = value
    require(tomllib.loads(current) == base, "Le profil privé diffère des seules substitutions attendues")
    (settings / "play.toml").write_text(current)
    libs = f"{stage / 'lib'}:{module_dir}"
    dependencies = subprocess.run(["ldd", str(stage / "kirari")],
                                  env={**os.environ, "LD_LIBRARY_PATH": libs},
                                  text=True, capture_output=True, check=True).stdout
    require("not found" not in dependencies, "Bibliothèque de l'application publique manquante")
    receipt = {"driver": DRIVER, "gpu_uuid": GPU, "application_sha256": PUBLIC_APP_SHA, "module_sha256": MODULE_SHA,
               "runtime_sha256": identities["vendor"], "module_dir": str(module_dir.resolve()),
               "cache_plan_sha256": exact_plans, "source": str(source), "source_sha256": prior["source_sha256"],
               "model_sha256": [sha(path) for path in model_paths], "models": [str(path) for path in model_paths],
               "user_profile_sha256": sha(data), "test_profile_sha256": sha(settings / "play.toml"),
               "lut_sha256": sha(lut), "show_fps": True, "input_rate": source_evidence["rate"], "factor": 4,
               "fixed_seconds": fixed.reader.DURATION, "gpu_accessed": False, "measured": False}
    dump(out / "preflight.json", receipt)
    print("Prévol CPU réussi · RC11 exacte · 11 plans · SPAN Balanced + RIFE 4.25 ×4 · profil isolé", flush=True)


def snapshot(path):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,temperature.gpu,power.draw,memory.used,utilization.gpu",
         "--format=csv,noheader"], text=True, timeout=10)
    path.write_text(output)
    verify_snapshot(path)


def verify_snapshot(path):
    row, = list(csv.reader(path.read_text().splitlines(), skipinitialspace=True))
    require(row[1:4] == ["NVIDIA GeForce RTX 4070 Ti", GPU, DRIVER], "Appareil ou nouveau pilote inattendu")


def verify_attempt(out, folder, receipt, grid):
    settings = out / "profile/settings"
    plans = out / "profile/cache/kirari/engines"
    verify_snapshot(folder / "gpu-before.csv")
    verify_snapshot(folder / "gpu-after.csv")
    command = load(folder / "command.json")
    require(command["driver"] == DRIVER and command["profile_sha256"] == receipt["test_profile_sha256"]
            and command["argv"][0] == str(out / "stage/kirari"), "Commande archivée différente du prévol")
    require(hash_paths(plans.glob("*.engine")) == receipt["cache_plan_sha256"]
            and sha(settings / "play.toml") == receipt["test_profile_sha256"], "Plans ou profil modifiés")
    log = (folder / "reader.log").read_text()
    metrics = tomllib.loads((folder / "reader.toml").read_text())
    route = fixed.validate_route(log, metrics, "nvidia", "motion", None)
    major, minor, patch = (int(part) for part in DRIVER.split("."))
    vk_driver = str((major << 22) | (minor << 14) | (patch << 6))
    require(metrics["driver"] in (DRIVER, vk_driver) and metrics["span_variant"] == "FP16 native"
            and "TensorRT 110500" in log and "plans en cache uniquement, constructeur désactivé" in log,
            "Identité du moteur chaud différente")
    require(tomllib.loads((settings / "play.toml").read_text())["stats"]["fps"], "Show FPS inactif")
    grade = fixed.reader.grade_evidence(log)
    require(grade["hdr10"] and grade["source"] and grade["gpu_approx_sum_ms"] > 0,
            "Grade HDR avant warp absent")
    presentation = fixed.reader.presentation_evidence(str(folder / "frames"))
    validation = fixed.reader.presentation_validation(presentation, metrics)
    require(not validation and abs(presentation["screen_hz"] - fixed.EXPECTED_HZ) < 0.5,
            "Présentation Wayland non qualifiée")
    cadence = fixed.pts_evidence(folder, grid, presentation)
    require(all(not row["outside_grid"] and row["phase_counts"][1] + row["phase_counts"][3] > 0
                for row in cadence.values()), "Les quarts attendus en ×4 sont absents")
    cover = fixed.requested_window_coverage(grid, presentation)
    report = {"completed": True, "driver": DRIVER, "route": route, "grade": grade, "coverage": cover,
              "cadence": cadence, "plans_preserved": True,
              "exact_lut_in_log": "HDR pile unique 65 point" in log,
              "log_sha256": sha(folder / "reader.log")}
    dump(folder / "result.json", report)
    print(f"{cover['confirmed']} / {cover['expected']} instants confirmés · grade HDR actif", flush=True)


def warp_comparison(out, folders):
    rows = {}
    for label, folder in folders.items():
        enabled = label.endswith("-b")
        log = (folder / "reader.log").read_text()
        reserve = re.findall(r"--l2-keep : (\d+) Mo de L2 persistant .*fenêtre au plus (\d+) Mo", log)
        require((len(reserve) == 1 and all(int(value) > 0 for value in reserve[0])) if enabled else not reserve,
                f"Réserve CUDA L2 inattendue au passage {label}")
        raw = tomllib.loads((folder / "reader.toml").read_text())
        warp, = (stage for stage in raw["gpu_stage"] if stage["name"] == "warp et mélange")
        require(warp["count"] > 0 and 0 < warp["median_ms"] <= warp["p95_ms"], "Mesures du warp invalides")
        report = load(folder / "result.json")
        rows[label] = {"reserve_mib": int(reserve[0][0]) if enabled else 0,
                       "warp": warp, "lag_p95_us": raw["lag_p95_us"],
                       "confirmed": report["coverage"]["confirmed"], "result": folder.name}
    comparisons = []
    for key in ("1", "2"):
        a = rows[f"{key}-a"]
        b = rows[f"{key}-b"]
        comparisons.append({"median_gain": 1 - b["warp"]["median_ms"] / a["warp"]["median_ms"],
                            "p95_gain": 1 - b["warp"]["p95_ms"] / a["warp"]["p95_ms"],
                            "coverage_ratio": b["confirmed"] / a["confirmed"],
                            "lag_p95_ratio": b["lag_p95_us"] / max(1, a["lag_p95_us"])})
    drift = {q: abs(rows["2-a"]["warp"][q] / rows["1-a"]["warp"][q] - 1) for q in ("median_ms", "p95_ms")}
    passes = max(drift.values()) <= 0.05 and all(
        c["median_gain"] >= 0.05 and c["p95_gain"] >= 0.05 and c["coverage_ratio"] >= 0.98
        and c["lag_p95_ratio"] <= 1.05 for c in comparisons)
    dump(out / "summary.json", {"rows": rows, "comparisons": comparisons, "control_drift": drift,
                                "screening_passed": passes})
    print(f"Fenêtre L2 CUDA · présélection {'réussie' if passes else 'refusée'}", flush=True)


def run(out, *, warp_l2_abba=False):
    receipt = load(out / "preflight.json")
    stage = out / "stage"
    profile = out / "profile"
    settings = profile / "settings"
    plans = profile / "cache/kirari/engines"
    app = stage / "kirari"
    module_dir = Path(receipt["module_dir"])
    module = stage / "kirari_backend_tensorrt.so"
    source = Path(receipt["source"])
    model_paths = list(map(Path, receipt["models"]))
    require(sha(app) == PUBLIC_APP_SHA and sha(module) == MODULE_SHA and sha(source) == receipt["source_sha256"]
            and [sha(p) for p in model_paths] == receipt["model_sha256"], "Identité du prévol modifiée")
    require(all(sha(module_dir / n) == h for n, h in receipt["runtime_sha256"].items()),
            "Bibliothèque NVIDIA remplacée après le prévol")
    require(hash_paths(plans.glob("*.engine")) == receipt["cache_plan_sha256"]
            and sha(settings / "play.toml") == receipt["test_profile_sha256"], "Plans ou profil modifiés après le prévol")
    _, grid = fixed.source_grid(source)
    with Path("/run/user/1000/kirari-banc-zml-1000.lock").open("rb") as first, SECONDARY_LOCK.open("rb") as second:
        for lock in (first, second):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prefix = "warp-l2-abba" if warp_l2_abba else "smoke"
        folder = out / prefix
        attempt = 1
        while folder.exists():
            attempt += 1
            folder = out / f"{prefix}-{attempt}"
        folder.mkdir()
        fixed.common.graphics_preflight(folder)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("KIRARI_AB_") and k not in ("LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH")}
        env.update(HOME=str(profile), TMPDIR=str(profile / "tmp"), TMP=str(profile / "tmp"), TEMP=str(profile / "tmp"),
                   XDG_DATA_HOME=str(profile / "data"), XDG_CONFIG_HOME=str(profile / "config"),
                   XDG_CACHE_HOME=str(profile / "cache"), XDG_STATE_HOME=str(profile / "state"),
                   LD_LIBRARY_PATH=f"{stage / 'lib'}:{module_dir}", SDL_VIDEODRIVER="wayland")
        passes = ("warm-a", "warm-b", "1-a", "1-b", "2-b", "2-a") if warp_l2_abba else (None,)
        measured = {}
        for label in passes:
            run_dir = folder if label is None else folder / label
            run_dir.mkdir(exist_ok=label is None)
            snapshot(run_dir / "gpu-before.csv")
            argv = [str(app), "play", str(source), "--debug", "--mute", "--no-resume", "--present=wayland",
                    "--window=1280x720", "--seconds=6", "--start=220", "--work-height=1080",
                    f"--model={model_paths[0]}", "--rife=4", "--motion=rife", f"--rife-model={model_paths[1]}",
                    f"--data-dir={settings}", f"--stats={run_dir / 'frames.tsv'}",
                    f"--bench-out={run_dir / 'reader.toml'}", "--span-native", "--no-scene-map", "--trt-cache-only"]
            if label and label.endswith("-b"):
                argv.append("--warp-l2")
            dump(run_dir / "command.json", {"argv": argv, "driver": DRIVER,
                                            "profile_sha256": receipt["test_profile_sha256"]})
            fixed.common.player_run(argv, run_dir / "reader.log", 60, env)
            snapshot(run_dir / "gpu-after.csv")
            verify_attempt(out, run_dir, receipt, grid)
            if label and not label.startswith("warm-"):
                measured[label] = run_dir
        if warp_l2_abba:
            warp_comparison(folder, measured)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--user-profile", type=Path, default=Path.home() / ".local/share/kirari")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-local-authorized", action="store_true")
    mode.add_argument("--warp-l2-abba", action="store_true", help="compare le cache L2 du warp sur la carte locale")
    mode.add_argument("--verify-attempt")
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.parent == UPGRADE and out.name.startswith("rc11-user-profile-x4-"), "Dossier de sortie inattendu")
    if args.run_local_authorized:
        run(out)
    elif args.warp_l2_abba:
        run(out, warp_l2_abba=True)
    elif args.verify_attempt:
        require(re.fullmatch(r"smoke(?:-[1-9]\d*)?", args.verify_attempt), "Nom de passage inattendu")
        receipt = load(out / "preflight.json")
        source = Path(receipt["source"])
        require(sha(source) == receipt["source_sha256"], "Source vidéo modifiée après le prévol")
        _, grid = fixed.source_grid(source)
        verify_attempt(out, out / args.verify_attempt, receipt, grid)
    else:
        prepare(out, args.user_profile)


if __name__ == "__main__":
    main()
