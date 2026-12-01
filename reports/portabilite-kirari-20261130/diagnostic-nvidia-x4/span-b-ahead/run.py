#!/usr/bin/env python3
"""Prévol et ABBA de SPAN B avant l'attente de slot sur le RC11 public exact."""

import argparse
import fcntl
import json
import os
import re
import shutil
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import qualify_profile_rc11 as rc11

UPGRADE = rc11.UPGRADE
BASE = UPGRADE / "rc11-user-profile-x4-v1"
OUT = UPGRADE / "rc11-user-profile-x4-span-b-ahead-v1"
ORDER = ("warm-a", "warm-b", "1-a", "1-b", "2-b", "2-a")
FLAG = "--span-b-ahead"
COUNTER = re.compile(r"SPAN B : (\d+) lancés avant le premier slot, (\d+) parvenus à une soumission "
                     r"d'écriture, ([0-9.]+) ms d'avance hôte cumulée jusqu'à cette soumission")


def verify_inputs(root, receipt):
    stage = root / "stage"
    profile = root / "profile"
    settings = profile / "settings"
    models = list(map(Path, receipt["models"]))
    source = Path(receipt["source"])
    module_dir = Path(receipt["module_dir"])
    rc11.require(rc11.sha(stage / "kirari") == rc11.PUBLIC_APP_SHA and
                 rc11.sha(stage / "kirari_backend_tensorrt.so") == rc11.MODULE_SHA and
                 rc11.sha(source) == receipt["source_sha256"] and
                 [rc11.sha(p) for p in models] == receipt["model_sha256"], "identité RC11, source ou poids modifiés")
    rc11.require(all(rc11.sha(module_dir / n) == h for n, h in receipt["runtime_sha256"].items()),
                 "bibliothèques NVIDIA différentes")
    plans = rc11.hash_paths((profile / "cache/kirari/engines").glob("*.engine"))
    rc11.require(plans == receipt["cache_plan_sha256"] and len(plans) == 11 and
                 rc11.sha(settings / "play.toml") == receipt["test_profile_sha256"], "plans ou profil différents")
    profile_data = tomllib.loads((settings / "play.toml").read_text())
    rc11.require(all(profile_data.get(table, {}).get(key) == value
                     for (table, key), value in rc11.PROFILE_RECIPE.items()), "recette HDR ×4 différente")
    lut_name = profile_data["grade"]["look"]
    rc11.require(Path(lut_name).name == lut_name and rc11.sha(settings / "luts" / lut_name) == receipt["lut_sha256"],
                 "LUT HDR différente")
    return source


def canonical_command():
    folder = BASE / "warp-l2-abba/1-a"
    recorded = rc11.load(folder / "command.json")
    argv = recorded["argv"]
    rc11.require(recorded["driver"] == rc11.DRIVER and rc11.load(folder / "result.json")["plans_preserved"] and
                 all(flag in argv for flag in ("--rife=4", "--seconds=6", "--start=220", "--trt-cache-only",
                                               "--span-native", "--motion=rife", "--present=wayland")) and
                 all(flag not in argv for flag in (FLAG, "--warp-l2", "--l2-keep")), "témoin RC11 différent")
    return argv


def launch_args(root, folder, base, enabled):
    replacements = {"--data-dir=": root / "profile/settings", "--stats=": folder / "frames.tsv",
                    "--bench-out=": folder / "reader.toml"}
    args = [str(root / "stage/kirari"), *base[1:]]
    args = [next((f"{flag}{path}" for flag, path in replacements.items() if arg.startswith(flag)), arg)
            for arg in args]
    return [*args, FLAG] if enabled else args


def prepare(root):
    receipt = rc11.load(BASE / "preflight.json")
    source = verify_inputs(BASE, receipt)
    base = canonical_command()
    source_info, _ = rc11.fixed.source_grid(source)
    rc11.require(source_info["rate"] == receipt["input_rate"] and receipt["factor"] == 4, "grille source différente")
    root.mkdir(mode=0o700)
    (root / "stage").symlink_to((BASE / "stage").resolve(), target_is_directory=True)
    profile, original = root / "profile", BASE / "profile"
    for name in ("settings", "config", "state", "tmp"):
        (profile / name).mkdir(parents=True)
    for name in ("cache", "data"):
        shutil.copytree(original / name, profile / name)
    settings = profile / "settings"
    shutil.copy2(original / "settings/settings.toml", settings / "settings.toml")
    (settings / "luts").symlink_to(profile / "data/kirari/luts", target_is_directory=True)
    text = (original / "settings/play.toml").read_text()
    expected = tomllib.loads(text)
    expected["engines"]["install_dir"] = str(settings / "moteurs")
    test = rc11.fixed.reader.setting(text, "engines", "install_dir", json.dumps(expected["engines"]["install_dir"]))
    rc11.require(tomllib.loads(test) == expected, "autre modification du profil")
    (settings / "play.toml").write_text(test)
    receipt = {**receipt, "test_profile_sha256": rc11.sha(settings / "play.toml"), "source_preflight": str(BASE),
               "experiment": "span-b-ahead", "pass_order": ORDER, "gpu_accessed": False}
    verify_inputs(root, receipt)
    proof_dir = root / "command-preview"
    a = launch_args(root, proof_dir, base, False)
    b = launch_args(root, proof_dir, base, True)
    rc11.require(a == b[:-1] and b[-1] == FLAG, "l’ablation modifie une autre option")
    rc11.dump(root / "preflight.json", receipt)
    rc11.dump(root / "planned-commands.json", {"A": a, "B": b})
    print("Prévol CPU · RC11 exacte · profil disjoint · A/B diffèrent par --span-b-ahead", flush=True)


def span_ahead_evidence(log, enabled):
    matches = [(int(queued), int(writes), float(lead)) for queued, writes, lead in COUNTER.findall(log)]
    rc11.require((len(matches) > 0 and all(0 <= writes <= queued for queued, writes, _ in matches) and
                  sum(item[1] for item in matches) > 0 and sum(item[2] for item in matches) > 0)
                 if enabled else not matches, "SPAN B anticipé non exercé ou présent dans le témoin")
    return {"ahead_queued": sum(m[0] for m in matches), "ahead_writes": sum(m[1] for m in matches),
            "lead_to_booked_write_ms_total": sum(m[2] for m in matches)}


def metrics(folder, enabled):
    log = (folder / "reader.log").read_text()
    raw = tomllib.loads((folder / "reader.toml").read_text())
    early = span_ahead_evidence(log, enabled)
    slots = re.findall(r"anneau : (\d+) attentes d'un slot libre, ([0-9.]+) ms en tout, la plus longue ([0-9.]+) ms", log)
    presentation = rc11.fixed.reader.presentation_evidence(str(folder / "frames"))
    coverage = rc11.load(folder / "result.json")["coverage"]
    return {**early, "lag_p95_us": raw["lag_p95_us"], "dropped": raw["dropped"], "missing": raw["missing"],
            "confirmed": coverage["confirmed"], "expected": coverage["expected"],
            "visible_fps": presentation["visible_fps"], "visible_p50_ms": presentation["visible_p50_ms"],
            "visible_p95_ms": presentation["visible_p95_ms"],
            "visible_p99_ms": presentation["visible_p99_ms"],
            "slot_waits": {"count": sum(int(x[0]) for x in slots), "total_ms": sum(float(x[1]) for x in slots),
                           "longest_ms": max((float(x[2]) for x in slots), default=0)},
            "gpu_stages": raw.get("gpu_stage", [])}


def compare(rows):
    checks = ("lag_p95_us", "visible_p95_ms", "visible_fps")
    drift = {k: abs(rows["2-a"][k] / max(1, rows["1-a"][k]) - 1) for k in checks}
    comparisons = []
    for key in ("1", "2"):
        a, b = rows[f"{key}-a"], rows[f"{key}-b"]
        ratios = {k: b[k] / max(1, a[k]) for k in ("lag_p95_us", "confirmed", "visible_p95_ms", "visible_p99_ms")}
        passes = (ratios["lag_p95_us"] <= .95 and ratios["confirmed"] >= .98 and ratios["visible_p95_ms"] <= 1.05 and
                  ratios["visible_p99_ms"] <= 1.05 and b["dropped"] <= a["dropped"] and b["missing"] <= a["missing"])
        comparisons.append({"pair": key, "ratios_b_over_a": ratios, "screening_passed": passes})
    stable = drift["lag_p95_us"] <= .05 and drift["visible_p95_ms"] <= .05 and drift["visible_fps"] <= .02
    return {"rows": rows, "comparisons": comparisons, "control_drift": drift, "aa_stable": stable,
            "screening_passed": stable and all(row["screening_passed"] for row in comparisons),
            "quality_qualified": False}


def run(root):
    receipt = rc11.load(root / "preflight.json")
    source = verify_inputs(root, receipt)
    _, grid = rc11.fixed.source_grid(source)
    base = canonical_command()
    profile, stage = root / "profile", root / "stage"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("KIRARI_AB_") and k not in ("LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH")}
    env.update(TMPDIR=str(profile / "tmp"), TMP=str(profile / "tmp"), TEMP=str(profile / "tmp"),
               XDG_DATA_HOME=str(profile / "data"), XDG_CONFIG_HOME=str(profile / "config"),
               XDG_CACHE_HOME=str(profile / "cache"), XDG_STATE_HOME=str(profile / "state"),
               LD_LIBRARY_PATH=f"{stage / 'lib'}:{receipt['module_dir']}", SDL_VIDEODRIVER="wayland")
    with Path("/run/user/1000/kirari-banc-zml-1000.lock").open("rb") as first, rc11.SECONDARY_LOCK.open("rb") as second:
        for lock in (first, second):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = root / "span-b-ahead-abba"
        folder.mkdir()
        rows = {}
        try:
            rc11.fixed.common.graphics_preflight(folder)
            for label in ORDER:
                dest = folder / label
                dest.mkdir()
                enabled = label.endswith("-b")
                argv = launch_args(root, dest, base, enabled)
                rc11.snapshot(dest / "gpu-before.csv")
                rc11.dump(dest / "command.json", {"argv": argv, "driver": rc11.DRIVER,
                                                  "profile_sha256": receipt["test_profile_sha256"]})
                rc11.fixed.common.player_run(argv, dest / "reader.log", 60, env)
                rc11.snapshot(dest / "gpu-after.csv")
                rc11.verify_attempt(root, dest, receipt, grid)
                result = metrics(dest, enabled)
                rc11.dump(dest / "span-ahead.json", result)
                if not label.startswith("warm-"):
                    rows[label] = result
            rc11.dump(folder / "summary.json", compare(rows))
        except Exception as error:
            rc11.dump(folder / "refusal.json", {"reason": str(error), "completed_measured": list(rows)})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--local-authorized", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    rc11.require(out.parent == UPGRADE and out.name.startswith("rc11-user-profile-x4-span-b-ahead-"),
                 "dossier d'expérience différent")
    if args.local_authorized:
        run(out)
    else:
        prepare(out)


if __name__ == "__main__":
    main()
