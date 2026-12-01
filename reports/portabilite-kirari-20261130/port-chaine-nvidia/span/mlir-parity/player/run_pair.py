#!/usr/bin/env python3
"""Prépare puis compare le même lecteur RIFE B2 ×4/HDR avec ou sans stem MLIR privé."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import tomllib

from prepare_injection import ARTIFACT, UP, need, read_abi, sha


HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[3] / "portable-full-export-v1"
sys.path.insert(0, str(REPORT))
import run_reader_fixed_x4 as fixed  # noqa: E402

MOTION_BUILD = UP / "mlir-parity/player/injection-motion-v1/receipt.json"
ROOT = UP / "mlir-parity/player"
MARKER = "SPAN MLIR privé actif : stem Balanced Nhwc16 16->256"
MODE = "dual_conf"
ARMS = ("control", "mlir")
MOTION_ENV = "KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE"
ENV_KEYS = ("LD_LIBRARY_PATH", "SDL_VIDEODRIVER", "HOME", "TMPDIR", "TEMP", "TMP", "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "VK_ICD_FILENAMES", "VK_DRIVER_FILES", MOTION_ENV)


def load(file):
    return json.loads(file.read_text())


def compact_inventory(inventory):
    return {name: {"sha256": row["sha256"], "bytes": row["bytes"]} for name, row in inventory.items()}


def derived_inventory(folder):
    return {entry.name: {"sha256": sha(entry), "bytes": entry.stat().st_size, "inode": entry.stat().st_ino,
                         "mtime_ns": entry.stat().st_mtime_ns} for entry in sorted(folder.iterdir()) if entry.is_file()}


def stage(base, module, directory):
    directory.mkdir()
    app = directory / "kirari"
    plugin = directory / "kirari_backend_vulkan.so"
    fixed.p.copy_reflink(Path(base["app"]), app)
    fixed.p.copy_reflink(module, plugin)
    for subdir in ("models", "luts"):
        path = (Path(base["app"]).parent / subdir).resolve(strict=True)
        need(path.is_dir(), f"fichiers du lecteur absents : {subdir}")
        (directory / subdir).symlink_to(path, target_is_directory=True)
    return app, plugin


def arm_for(arm, directory, prepared, source, base, src_profile, module, artifact):
    directory.mkdir()
    app, plugin = stage(base, module, directory / "bin")
    profile = directory / "state"
    cache = fixed.motion.make_profile(src_profile, profile)
    current = fixed.p.inventory(cache)
    need(compact_inventory(current) == compact_inventory(src_profile["cache_initial"])
         and current[base["expected_new_span_key"]]["sha256"] == artifact,
         f"cache chaud du bras {arm} différent")
    models = cache.parent.parent / "modeles"
    derived = derived_inventory(models)
    need(compact_inventory(derived) == compact_inventory(derived_inventory(Path(src_profile["models"]))),
         f"modèles dérivés du bras {arm} différents")
    return {"app": str(app), "app_sha256": sha(app), "module": str(plugin), "module_sha256": sha(plugin),
            "profile": str(profile), "cache": str(cache), "cache_initial": current, "models": str(models),
            "models_initial": derived, "base_settings": prepared["variants"][MODE], "video": source["argv"][2]}


def prepare(work, order):
    need(not work.exists(), "dossier de préparation déjà utilisé")
    prepared, source, base, src_profile = fixed.motion.preflight()
    player = load(MOTION_BUILD)
    candidate, control = Path(player["plugin"]), Path(base["module"])
    need(sha(candidate) == player["plugin_sha256"] and sha(control) == player["control_module_sha256"]
         == base["module_sha256"] and len(player["rife_motion_shaders_unchanged"]) >= 5 and
         read_abi(candidate) == read_abi(control), "le plugin ne dérive pas du lecteur RIFE motion authentique")
    artifact = sha(ARTIFACT)
    need(artifact == player["stock_artefact_sha256"], "plan SPAN différent")
    source_evidence, grid = fixed.source_grid(source["argv"][2])
    work.mkdir(parents=True)
    arms = {name: arm_for(name, work / name, prepared, source, base, src_profile,
                          control if name == "control" else candidate, artifact) for name in ARMS}
    need(arms["control"]["app_sha256"] == arms["mlir"]["app_sha256"] == base["app_sha256"], "lecteur différent")
    need(arms["control"]["module_sha256"] != arms["mlir"]["module_sha256"], "modules identiques")
    seq = ARMS if order == "pair" else (*ARMS, *reversed(ARMS))
    cells = []
    for index, name in enumerate(seq, 1):
        arm = arms[name]
        cell = work / f"{index}-{name}"
        cell.mkdir()
        rec = {**arm["base_settings"], **{k: arm[k] for k in ("profile", "app", "module", "module_sha256")}}
        record, config, argv, env = fixed.prepare_cell(prepared, MODE, rec, cell, source["argv"][2], "motion")
        for flag, model in (("--model=", "span"), ("--rife-model=", "rife")):
            path, = [word.removeprefix(flag) for word in argv if word.startswith(flag)]
            need(sha(Path(path)) == prepared[model]["sha256"], f"poids de la commande {name} : {model}")
        need(env.get(MOTION_ENV) == "1" and "--rife=4" in argv and "--rife-image" not in argv,
             "recette fixe B2 motion absente")
        row = {"arm": name, "folder": str(cell), "argv": argv, "env": {k: env[k] for k in ENV_KEYS if k in env},
               "config": config, "settings": record["settings"], "settings_sha256": sha(cell / "play-requested.toml"),
               "app_sha256": arm["app_sha256"], "module": arm["module"], "module_sha256": arm["module_sha256"],
               "span_plan_sha256": artifact, "rife_model_sha256": prepared["rife"]["sha256"],
               "span_model_sha256": prepared["span"]["sha256"], "source_sha256": source["source_sha256"]}
        fixed.common.dump(cell / "command.json", row)
        cells.append(row)
    fixed.common.dump(work / "source-pts.json", {**source_evidence, "sha256": source["source_sha256"], "grid": grid})
    fixed.common.dump(work / "prepared.json", {"mode": "SPAN + RIFE B2 ×4/HDR/Show FPS", "gpu_accessed": False,
                     "artifact_sha256": artifact, "span_key": base["expected_new_span_key"], "arms": arms,
                     "prepared_cells": cells, "source": source_evidence, "source_sha256": source["source_sha256"],
                     "injection_receipt_sha256": sha(MOTION_BUILD)})
    print(json.dumps({"cpu_preflight": True, "order": seq, "workspace": str(work), "pts": len(grid)}, ensure_ascii=False))


def cell_run(cell, arm, span_key, grid):
    folder = Path(cell["folder"])
    log_path = folder / "reader.log"
    row = {"arm": cell["arm"], "completed": False, "integrity": False}
    try:
        need(not log_path.exists() and sha(Path(cell["argv"][0])) == cell["app_sha256"] and
             sha(Path(cell["module"])) == cell["module_sha256"] and
             sha(Path(cell["settings"]) / "play.toml") == cell["settings_sha256"], "état du lecteur préparé différent")
        before = fixed.p.inventory(Path(arm["cache"]))
        need(before == arm["cache_initial"], "cache préchauffé altéré")
        need(derived_inventory(Path(arm["models"])) == arm["models_initial"], "modèles dérivés altérés")
        fixed.common.dump(folder / "cache-before.json", before)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("KIRARI_AB_", "VK_")) and
               k not in ("LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH")}
        env.update(cell["env"])
        fixed.common.graphics_preflight(folder)
        fixed.common.snapshot(folder / "gpu-before.csv")
        fixed.common.player_run(cell["argv"], log_path, 120, env)
        log = log_path.read_text()
        row["log_sha256"] = sha(log_path)
        row["injections"] = log.count(MARKER)
        need(bool(row["injections"]) == (cell["arm"] == "mlir") and "SPAN MLIR privé :" not in log and
             not re.search(r"SPAN refusé après la préparation|artefact Vulkan refusé", log, re.I),
             "route SPAN MLIR absente, repli ou injection inattendue")
        after = fixed.p.inventory(Path(arm["cache"]))
        row["cache_evidence"] = fixed.campaign.cache_evidence(MODE, before, after)
        fixed.common.dump(folder / "cache-after.json", after)
        need(derived_inventory(Path(arm["models"])) == arm["models_initial"] and
             sha(Path(cell["module"])) == cell["module_sha256"], "module ou modèles altérés pendant le test")
        metrics = tomllib.loads((folder / "reader.toml").read_text())
        present = fixed.reader.presentation_evidence(str(folder / "frames"))
        row.update(player_metrics=metrics, presentation=present,
                   cadence=fixed.pts_evidence(folder, grid, present), grade=fixed.reader.grade_evidence(log))
        row['requested_window_coverage'] = fixed.requested_window_coverage(grid, present)
        row["route"] = fixed.validate_route(log, metrics, MODE, "motion", span_key)
        row["output_shape"] = [3840, 2160]
        expected = tomllib.loads((Path(cell["settings"]) / "play.toml").read_text())
        need(expected["stats"]["fps"] is True and expected["interpolation"]["auto"] is False and
             expected["interpolation"]["rife"] == 4 and expected["grade"]["enabled"] is True and
             expected["hdr"]["output"] == "on" and expected["image"]["temporal_fix"] == "off", "profil modifié")
        row["integrity"] = True
        row["presentation_errors"] = fixed.reader.presentation_validation(present, metrics)
        need(not row["presentation_errors"] and abs(present["screen_hz"] - fixed.EXPECTED_HZ) < 0.5,
             "écran ou présentation Wayland différente")
        need(row["grade"]["hdr10"] and row["grade"]["source"] and row["grade"]["gpu_approx_sum_ms"] > 0 and
             row["route"]["rife_timing_delta"] == 0, "grade ou compteurs RIFE incomplets")
        for sample in row["cadence"].values():
            need(not sample["outside_grid"] and sample["phase_counts"][1] + sample["phase_counts"][3] > 0,
                 "quarts ×4 absents ou PTS hors grille")
        row["completed"] = True
    except Exception as exc:
        row["reason"] = str(exc)
    finally:
        if (folder / "gpu-before.csv").exists():
            try:
                fixed.common.snapshot(folder / "gpu-after.csv")
            except Exception as exc:
                row.update(completed=False, gpu_after_reason=str(exc))
        fixed.common.dump(folder / "result.json", row)
    print(json.dumps({"arm": row["arm"], "completed": row["completed"], "reason": row.get("reason"),
                      "injections": row.get("injections")}, ensure_ascii=False), flush=True)
    return row


def run(work):
    manifest = load(work / "prepared.json")
    source = load(work / "source-pts.json")
    grid = {int(k): v for k, v in source["grid"].items()}
    need(not (work / "summary.json").exists() and manifest["injection_receipt_sha256"] == sha(MOTION_BUILD) and
         manifest["source_sha256"] == sha(Path(manifest["prepared_cells"][0]["argv"][2])), "lecture préparée différente")
    locks = (Path("/run/user/1000/kirari-banc-zml-1000.lock"), fixed.p.ROOT / "build/chantier-nvidia/rtx.lock")
    with locks[0].open("rb") as primary, locks[1].open("rb") as secondary:
        for lock in (primary, secondary):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = [cell_run(cell, manifest["arms"][cell["arm"]], manifest["span_key"], grid)
                for cell in manifest["prepared_cells"]]
    views = [r["presentation"] for r in rows if "presentation" in r]
    same_window = len(views) == len(rows) and all(max(v[key] for v in views) - min(v[key] for v in views) <= 42_000
                                                for key in ("first_pts_us", "last_pts_us"))
    complete = all(r["completed"] for r in rows) and same_window
    fixed.common.dump(work / "summary.json", {"completed": complete, "same_window": same_window, "rows": rows,
                                              "prepared_sha256": sha(work / "prepared.json")})
    return 0 if complete else 3


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    parser.add_argument("--work", type=Path, default=ROOT / "reader-fixed-x4-pair-v1")
    parser.add_argument("--order", choices=("pair", "abba"), default="pair")
    args = parser.parse_args()
    work = args.work.resolve()
    need(work.is_relative_to(ROOT.resolve()) and work != ROOT.resolve(), "dossier réservé à la campagne privée requis")
    if args.mode == "prepare":
        prepare(work, args.order)
    else:
        raise SystemExit(run(work))
