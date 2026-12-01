#!/usr/bin/env python3
"""Prépare le lecteur Wayland ×4 et réutilise la même mesure pour témoin et rejeu RIFE."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "portable-full-export-v1"))
import run_reader_fixed_x4 as fixed

p = fixed.p
require = fixed.require
dump = fixed.common.dump
ROUTE = "dual_conf"
REPLAY_TAG = r"RIFE rejeu Vulkan privé : (\d+) Both, (\d+) Second, (\d+) None, (\d+) à chaud, (\d+) refus de capture"


def stage_candidate(base, candidate_receipt=None):
    original_app = Path(base["app"])
    original_module = Path(base["module"])
    require(p.sha(original_app) == base["app_sha256"], "Lecteur Vulkan témoin modifié")
    require(p.sha(original_module) == base["module_sha256"], "Module Vulkan témoin modifié")
    if candidate_receipt is not None:
        candidate = fixed.motion.load(candidate_receipt)
        app, module = (Path(candidate[name]) for name in ("app", "module"))
        require(app.parent == module.parent and not app.is_symlink()
                and p.sha(app) == candidate["app_sha256"] == base["app_sha256"]
                and p.sha(module) == candidate["module_sha256"] != base["module_sha256"],
                "Stage du module généré incompatible")
        for name in ("models", "luts"):
            require((app.parent / name).resolve() == (original_app.parent / name).resolve(),
                    f"Ressource {name} différente")
        return {**base, "app": str(app), "module": str(module), "module_sha256": candidate["module_sha256"],
                "candidate_receipt_sha256": p.sha(candidate_receipt)}
    compiled = fixed.motion.load(HERE / "private-build-v1.json")
    replacement = HERE / "build-private/kirari_backend_vulkan.so"
    require(p.sha(replacement) == compiled["module_sha256"] != base["module_sha256"],
            "Module RIFE rejeu différent du build enregistré")
    stage = HERE / "build-private/reader-bin"
    stage.mkdir(exist_ok=True)
    links = {replacement.name: replacement,
             **{name: (original_app.parent / name).resolve() for name in ("models", "luts")}}
    for name, target in links.items():
        link = stage / name
        require(target.is_file() or target.is_dir(), f"Fichier manquant {name}")
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=target.is_dir())
        require(link.resolve() == target, f"Cible du lanceur inattendue {name}")
    # L'application résout ses modules relativement à /proc/self/exe. Elle doit résider ici.
    app = stage / "kirari"
    if not app.exists():
        p.copy_reflink(original_app, app)
    require(not app.is_symlink(), "Lecteur candidat doit être copié dans sa distribution")
    actual = {**base, "app": str(app), "module": str(stage / replacement.name),
              "module_sha256": compiled["module_sha256"]}
    require(p.sha(actual["app"]) == p.sha(base["app"]) == actual["app_sha256"], "Application témoin/candidat")
    return actual


def preflight(candidate_receipt=None):
    prepared = fixed.campaign.preflight(export=False, selection=(fixed.NVIDIA, ROUTE), check_play=False)
    _, source, base, cfg = fixed.motion.preflight()
    candidate = stage_candidate(base, candidate_receipt)
    require(source["source_sha256"] == p.sha(source["argv"][2]), "Vidéo différente du témoin")
    source_evidence, grid = fixed.source_grid(source["argv"][2])
    nvidia = prepared["variants"][fixed.NVIDIA]
    drain = fixed.motion.load(fixed.reader.DRAIN_RECEIPT)
    require(drain["parent_app_sha256"] == nvidia["app_sha256"] and p.sha(drain["app"]) == drain["app_sha256"]
            and Path(drain["app"]).parent == Path(nvidia["app"]).parent, "Application NVIDIA de mesure différente")
    nvidia.update(app=drain["app"], app_sha256=drain["app_sha256"])
    require(p.sha(nvidia["module"]) == nvidia["module_sha256"], "Module NVIDIA différent")
    versions = {"nvidia": nvidia, "vulkan-temoin": base, "vulkan-rejeu": candidate}
    evidence = {}
    with tempfile.TemporaryDirectory(prefix="kirari-rife-replay-x4-", dir="/tmp") as temp:
        for name, version in versions.items():
            variant = fixed.NVIDIA if name == "nvidia" else ROUTE
            folder = Path(temp) / name
            folder.mkdir()
            record = {**prepared["variants"][variant], "app": version["app"], "profile": str(folder)}
            _, config, argv, env = fixed.prepare_cell(prepared, variant, record, folder, source["argv"][2], "motion")
            weights = {}
            for option, model in (("--model=", "span"), ("--rife-model=", "rife")):
                path, = [word.removeprefix(option) for word in argv if word.startswith(option)]
                require(p.sha(path) == prepared[model]["sha256"], f"Poids {name} {model}")
                weights[model] = {"path": path, "sha256": p.sha(path)}
            evidence[name] = {"app": version["app"], "app_sha256": p.sha(version["app"]),
                              "module": version["module"], "module_sha256": p.sha(version["module"]),
                              "show_fps": config["stats"]["fps"], "factor": config["interpolation"]["rife"],
                              "weights": weights, "fixed_options": [word for word in argv if word.startswith(
                                  ("--rife=", "--start=", "--seconds=", "--present=", "--motion="))],
                              "motion_opt_in": env.get("KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE")}
    receipt_path = (candidate_receipt.parent if candidate_receipt else HERE) / "reader-x4-cpu-preflight.json"
    receipt = {"source_sha256": source["source_sha256"], "source_rate": source_evidence["rate"], "models": evidence,
               "expected_screen_hz": fixed.EXPECTED_HZ, "start_seconds": fixed.reader.START,
               "duration_seconds": fixed.reader.DURATION, "gpu_accessed": False, "measured": False}
    if receipt_path.is_file():
        require(json.loads(receipt_path.read_text()) == receipt, "Prévol CPU différent du reçu")
    else:
        dump(receipt_path, receipt)
    return prepared, source, source_evidence, grid, versions, cfg


def identity(version):
    require(p.sha(version["app"]) == version["app_sha256"], "Application modifiée")
    require(p.sha(version["module"]) == version["module_sha256"], "Module modifié")


def run(prepared, source, source_evidence, grid, versions, cfg, out, mode, smoke):
    first = "vulkan-temoin" if mode == "replay" else "nvidia"
    second = "vulkan-rejeu"
    order = ([(second, False)] if smoke else
             [(first, True), (second, True), (first, False), (second, False), (second, False), (first, False)])
    locks = [Path("/run/user/1000/kirari-banc-zml-1000.lock"), p.ROOT / "build/chantier-nvidia/rtx.lock"]
    require(not out.exists(), "Le dossier de cette campagne existe déjà")
    with locks[0].open("rb") as primary, locks[1].open("rb") as secondary:
        for lock in (primary, secondary):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir()
        profiled = {}
        for role in ((second,) if smoke else (first, second)):
            if role == "nvidia":
                continue
            profile = out / f"profile-{role}"
            profiled[role] = (versions[role], profile, fixed.motion.make_profile(cfg, profile))
        rows = []
        for i, (role, warmup) in enumerate(order):
            version = versions[role]
            identity(version)
            folder = out / f"{i + 1}-{role}"
            variant = fixed.NVIDIA if role == "nvidia" else ROUTE
            row = fixed.measure(prepared, variant, source, grid, folder, "motion", profiled.get(role), warmup)
            identity(version)
            log = folder / "reader.log"
            counters = re.findall(REPLAY_TAG, log.read_text()) if log.is_file() else []
            valid = (len(counters) == 1 and int(counters[0][4]) == 0 and
                     sum(map(int, counters[0][:3])) == row.get("settings_evidence", {}).get("rife_passes", -1)
                     if role == second else not counters)
            row.update(role=role, replay_counters=[list(map(int, group)) for group in counters])
            if not valid:
                row.update(completed=False, replay_reason="Couverture du rejeu intégré absente ou incomplète")
            dump(folder / "replay-result.json", row)
            rows.append(row)
            if not row["completed"]:
                break
        windows = [(row["presentation"]["first_pts_us"], row["presentation"]["last_pts_us"])
                   for row in rows if row["completed"] and not row["warmup"]]
        same_window = len(windows) == (1 if smoke else 4) and all(max(values) - min(values) <= 42_000
                                                                  for values in zip(*windows))
        complete = len(rows) == len(order) and all(row["completed"] for row in rows) and same_window
        dump(out / "summary.json", {"completed": complete, "rows": rows, "mode": mode, "smoke": smoke,
                                   "candidate_receipt_sha256": versions[second].get("candidate_receipt_sha256"), "order": order,
                                   "source_sha256": source["source_sha256"], "source": source_evidence,
                                   "show_fps": True, "factor": 4, "same_window": same_window, "windows": windows})
    return 0 if complete else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-authorized", action="store_true")
    parser.add_argument("--mode", choices=("replay", "nvidia"), default="replay")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--candidate-receipt", type=Path, help="Reçu d’un stage privé déjà compilé")
    parser.add_argument("--smoke", action="store_true", help="Vérifie le candidat seul, sans comparer la cadence")
    args = parser.parse_args()
    require(not args.local_authorized or args.output is not None, "Répertoire de mesure requis")
    stage = preflight(args.candidate_receipt.resolve() if args.candidate_receipt else None)
    print("Prévol CPU ×4 Wayland réussi, modèles appariés, Show FPS actif.")
    return run(*stage, args.output.resolve(), args.mode, args.smoke) if args.local_authorized else 0


if __name__ == "__main__":
    raise SystemExit(main())
