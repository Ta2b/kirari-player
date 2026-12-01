#!/usr/bin/env python3
"""Reconstitue les deux bras RC11 et prépare une unique paire Nsight Systems."""

import argparse
import csv
import fcntl
import json
import os
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
JOB = ROOT / "reports/tfix-window-n2-20261130/candidate"
OLD = JOB / "gpu-warm-abba-20261130"
COLD = JOB / "gpu-cold-20261130"
NSYS = "/usr/bin/nsys"
DRIVER = "620.73.04"
DRIVING_ARMS = {"A": "00-A", "B": "01-B"}
FILE_LIMIT = 128 * 1024**2
DERIVED_SHA = "32cb91ee9b11fbdd17042be675a05105c5f6b78c5dbaa63b21727ea3314831d7"
N2_SHA = "c1ef63345e431e7cc2a9667d2caeb0b78370ecaef5752eb499c087a2c65088c1"

sys.path.insert(0, str(JOB))
from cold_reader import baseline, environment, prepare_profile, require, sha, plans, uuid

sys.path.insert(0, str(ROOT / "tools/bench"))
from nvidia_ablation_e2e import presentation_evidence
from tfix_native.nsys_window_profile import analyze
from overlap import analyze_overlap


def load(path):
    return json.loads(path.read_text())


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def validate_archive():
    commands = {arm: load(OLD / name / "command.json") for arm, name in DRIVING_ARMS.items()}
    manifest = load(JOB / "relink/manifest.json")["arms"]
    cold = load(COLD / "result.json")
    require(cold["cold_local"] and cold["native_N2_selected"] and cold["independent_window_exact"],
            "preuve de qualité N2 locale absente")
    a, b = (commands[arm]["plans"] for arm in "AB")
    n2 = cold["new_plan"]
    require(len(a) == 11 and {**a, n2: N2_SHA} == b and len(b) == 12 and a == plans(baseline / "engines"),
            "cache historique A/B différent")
    require(cold["sha256"] == N2_SHA and sha(COLD / n2) == N2_SHA, "moteur N2 local différent")
    require((COLD / (n2 + ".sha256")).read_text().split()[0] == N2_SHA, "reçu N2 différent")
    require(load(COLD / (n2 + ".layers.json"))["Layers"], "Inspector N2 absent")
    derived = JOB / "conf-n2-derived.onnx"
    require(sha(derived) == DERIVED_SHA, "ONNX N2 dérivé différent")
    derived_name = f"tfix-s1-conf-n2-v1-{DERIVED_SHA}.onnx"
    require(derived_name in (COLD / (n2 + ".build.log")).read_text(), "ONNX N2 absent de l’argv constructeur")
    archived_source = Path(commands["A"]["argv"][2])
    source_sha = load(baseline.parents[2] / "fixture.json")["sha256"]
    require(sha(archived_source) == source_sha, "clip historique différent")

    def fixed_recipe(arm):
        return [v for v in commands[arm]["argv"][1:]
                if not v.startswith(("--data-dir=", "--stats=", "--bench-out="))]

    require(fixed_recipe("A") == fixed_recipe("B") and "--trt-cache-only" in fixed_recipe("A"),
            "recettes historiques A/B divergentes")
    for arm, command in commands.items():
        stage = Path(command["argv"][0]).parent
        require(stage == Path(manifest[arm]["stage"]) and sha(stage / "kirari") == manifest[arm]["kirari_sha256"],
                "lecteur historique différent")
        require(sha(stage / "kirari_backend_tensorrt.so") == command["module_sha256"] == manifest[arm]["backend_sha256"],
                "module historique différent")
        for value in fixed_recipe(arm):
            if value.startswith(("--model=", "--rife-model=")):
                require(Path(value.split("=", 1)[1]).is_file(), "modèle principal absent")
    return commands, n2, derived, derived_name, source_sha


def profile_paths(work, commands, n2, derived, derived_name):
    for arm in "AB":
        profile = prepare_profile(work, arm, {"cache_before": commands["A"]["plans"]})
        cache = profile / "cache/kirari"
        if arm == "B":
            shutil.copy2(derived, cache / "modeles" / derived_name)
            for suffix in ("", ".sha256", ".layers.json"):
                shutil.copy2(COLD / (n2 + suffix), cache / "engines" / (n2 + suffix))
            require(sha(cache / "modeles" / derived_name) == DERIVED_SHA, "copie du dérivé N2 différente")
        require(plans(cache / "engines") == commands[arm]["plans"], f"cache {arm} reconstitué différent")


def exec_bounded(argv, log, timeout, env=None):
    def cap_file():
        resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_LIMIT, FILE_LIMIT))

    with log.open("wb") as stream:
        proc = subprocess.Popen(argv, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True, preexec_fn=cap_file)
        try:
            require(proc.wait(timeout=timeout) == 0, f"échec du processus, voir {log}")
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
            raise RuntimeError(f"délai dépassé, voir {log}") from None
    return proc.pid


def snapshot(path):
    values = subprocess.check_output([
        "nvidia-smi", "-i", uuid,
        "--query-gpu=uuid,driver_version,temperature.gpu,power.draw,utilization.gpu,clocks.sm,clocks.mem",
        "--format=csv,noheader,nounits",
    ], text=True).strip()
    path.write_text(values + "\n")
    require(values.split(", ")[:2] == [uuid, DRIVER], "identité RTX/pilote différente")


def player_launch(out, profile, entry, settings):
    stage = Path(entry["argv"][0]).parent
    replacements = {"--data-dir=": settings, "--stats=": out / "player.tsv",
                    "--bench-out=": out / "player.toml"}
    argv = [next((f"{flag}{path}" for flag, path in replacements.items() if arg.startswith(flag)), arg)
            for arg in entry["argv"]]
    env = environment(profile, stage, out)
    env.pop("LD_DEBUG", None)
    env.pop("LD_DEBUG_OUTPUT", None)
    return argv, env


def validate_playback(out, profile, entry, arm):
    if profile is not None:
        require(plans(profile / "cache/kirari/engines") == entry["plans"], "plan modifié ou construit pendant la lecture")
    log = (out / "player.log").read_text(errors="replace")
    required = ("plans en cache uniquement, constructeur désactivé", "stabilisation temporelle light fusionnée",
                "RIFE fusionné chargé : 1920×1088, 5 blocs", "RIFE natif repris du verdict gardé",
                "SPAN FP16 : Winograd vertical retenu,")
    require(all(key in log for key in required) and ("N2 série retenue" in log) == (arm == "B") and
            not re.search(r"DeviceLost|lecture sans elle|Vulkan à la place|construction de aji-v3-", log, re.I),
            "route observée différente ou garde N2 refusée")
    player = tomllib.loads((out / "player.toml").read_text())
    pres = presentation_evidence(str(out / "player"))
    require(player["engine"] == "tensorrt" and player["work_height"] == 1080 and player["new_frames"] > 0 and
            not pres["validation"] and pres["coverage"] >= .9, "lecture ou présentation invalide")
    return player, pres, log


def capture(out, profile, entry, arm):
    argv, env = player_launch(out, profile, entry, profile / "settings")
    cmd = [NSYS, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--cuda-graph-trace=node",
           "--delay=4", "--duration=6", "--kill=none", "--wait=primary", "--force-overwrite=false",
           f"--output={out / 'trace'}", *argv]
    dump(out / "command.json", {"arm": arm, "argv": cmd, "plans": entry["plans"],
                                "module_sha256": entry["module_sha256"]})
    snapshot(out / "gpu-before.csv")
    exec_bounded(cmd, out / "player.log", 50, env)
    snapshot(out / "gpu-after.csv")
    _, pres, _ = validate_playback(out, profile, entry, arm)
    trace = out / "trace.nsys-rep"
    require(trace.is_file() and 0 < trace.stat().st_size <= FILE_LIMIT, "rapport Nsight absent ou hors borne")
    sql = profile / "trace.sqlite"
    exec_bounded([NSYS, "export", "--type=sqlite", "--force-overwrite=false", f"--output={sql}", str(trace)],
                 out / "export.log", 20)
    stages = analyze(sql)
    require(stages["windows_complete"] >= 12, "portion steady insuffisante, essai non interprétable")
    dump(out / "stages.json", stages)
    overlaps = analyze_overlap(sql, stages["steady_start_ns"])
    dump(out / "head-overlap.json", overlaps)
    return {"trace_sha256": sha(trace), "sqlite_sha256": sha(sql), "windows": stages["windows_complete"],
            "node_counts": stages["node_counts"], "streams_per_window": stages["streams_per_window"],
            "window_span": stages["window_span"], "head": stages["stages"]["head"],
            "head_overlap": overlaps, "presentation_coverage": pres["coverage"]}


def read_perf(out, profile, entry, arm):
    report, pres, log = validate_playback(out, profile, entry, arm)
    stage = [stage for stage in report["gpu_stage"] if stage["name"] == "TemporalFix fusionné fenêtre 1920×1080"]
    late = re.findall(r"retard p95 ([0-9.]+) ms", log)
    require(len(stage) == 1 and stage[0]["count"] > 0 and len(late) == 1, "fenêtre ou retard absent")
    require(stage[0]["median_ms"] > 0 and stage[0]["p95_ms"] > 0 and pres["media_span_us"] >= 5_900_000 and
            pres["visible_fps"] > 0 and pres["visible_p99_ms"] > 0, "lecture trop courte ou mesures non valides")
    return {"arm": arm, "tfix_p50_ms": stage[0]["median_ms"], "tfix_p95_ms": stage[0]["p95_ms"],
            "tfix_windows": stage[0]["count"], "late_p95_ms": float(late[0]), "new_frames": report["new_frames"],
            "dropped": report["dropped"], "missing": report["missing"], "confirmed": pres["feedback"],
            "coverage": pres["coverage"], "visible_fps": pres["visible_fps"], "visible_p99_ms": pres["visible_p99_ms"]}


def read_sampled_vram(path, pid):
    samples = []
    with path.open() as stream:
        for row in csv.reader(stream, skipinitialspace=True):
            if len(row) == 3 and row[0] == uuid and row[1] == str(pid):
                value = row[2].split()
                if value and value[0].isdigit():
                    samples.append(int(value[0]))
    return {"vram_peak_mib_sampled": max(samples, default=None), "vram_samples": len(samples)}


def reader(out, profile, entry, arm):
    settings = profile / f"settings-{out.name}"
    shutil.copytree(profile / "settings", settings)
    play = settings / "play.toml"
    text, count = re.subn(r"^install_dir = .+$", f"install_dir = {json.dumps(str(settings / 'moteurs'))}",
                          play.read_text(), flags=re.M)
    require(count == 1, "réglages non isolés")
    play.write_text(text)
    argv, env = player_launch(out, profile, entry, settings)
    dump(out / "command.json", {"arm": arm, "argv": argv, "plans": entry["plans"],
                                "module_sha256": entry["module_sha256"]})
    snapshot(out / "gpu-before.csv")
    vram = out / "process-vram.csv"
    with vram.open("wb") as stream:
        monitor = subprocess.Popen(["nvidia-smi", "-i", uuid, "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
                                    "--format=csv,noheader,nounits", "--loop-ms=250"], stdout=stream, stderr=stream)
        try:
            pid = exec_bounded(argv, out / "player.log", 50, env)
        finally:
            monitor.terminate()
            try:
                monitor.wait(timeout=2)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait(timeout=2)
    snapshot(out / "gpu-after.csv")
    result = {**read_perf(out, profile, entry, arm), **read_sampled_vram(vram, pid)}
    dump(out / "result.json", result)
    return result


def decide_abba(runs):
    require("".join(run["arm"] for run in runs) == "ABBA", "ordre ABBA incomplet")
    stages = ("tfix_p50_ms", "tfix_p95_ms")
    fields = (*stages, "late_p95_ms", "new_frames", "dropped", "missing", "confirmed", "coverage", "visible_fps",
              "visible_p99_ms")
    medians = {arm: {k: statistics.median(run[k] for run in runs if run["arm"] == arm) for k in fields}
               for arm in "AB"}
    witness_drift = {k: abs(runs[0][k] - runs[3][k]) / medians["A"][k] for k in (*stages, "visible_fps")}
    witness_stable = all(witness_drift[k] <= .05 for k in stages) and witness_drift["visible_fps"] <= .02
    adjacent_gains = [{k: 1 - runs[b][k] / runs[a][k] for k in stages} for a, b in ((0, 1), (3, 2))]
    gains_stable = all(gains[k] >= .05 for gains in adjacent_gains for k in stages)
    a, b = medians["A"], medians["B"]
    reader_maintained = b["visible_fps"] >= a["visible_fps"] * .98 and all(
        b[k] <= a[k] for k in ("dropped", "missing", "late_p95_ms", "visible_p99_ms"))
    return {"scope": "lecture cache seul non profilée, préqualification sur une source", "runs": runs,
            "arm_medians": medians, "aa_relative_drift": witness_drift, "aa_stable": witness_stable,
            "adjacent_ab_tfix_gains": adjacent_gains, "tfix_gains_stable": gains_stable,
            "reader_maintained": reader_maintained, "candidate": witness_stable and gains_stable and reader_maintained}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-authorized", action="store_true")
    parser.add_argument("--mode", choices=("nsys", "abba"), default="nsys")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    require(args.local_authorized == (args.out is not None), "--out est réservé à l’essai GPU")
    commands, n2, derived, derived_name, source_sha = validate_archive()
    with tempfile.TemporaryDirectory(prefix="kirari-tfix-n2-nsys-", dir="/tmp") as work:
        work = Path(work)
        profile_paths(work, commands, n2, derived, derived_name)
        proof = {"mode": args.mode, "stock_plans": len(commands["A"]["plans"]), "candidate_plans": len(commands["B"]["plans"]),
                 "n2_engine_sha256": N2_SHA, "n2_onnx_sha256": DERIVED_SHA, "source_sha256": source_sha}
        if not args.local_authorized:
            print(json.dumps({"scope": "prévol CPU, deux profils reconstitués, zéro accès GPU", **proof}, indent=2))
            return
        with Path("/run/user/1000/kirari-banc-zml-1000.lock").open("rb") as a, \
                (ROOT / "build/chantier-nvidia/rtx.lock").open("rb") as b:
            for lock in (a, b):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for name in ("kirari", "trtexec", "nsys", "ncu"):
                require(subprocess.run(["pgrep", "-x", name], stdout=subprocess.DEVNULL).returncode == 1,
                        f"processus concurrent {name}")
            out = args.out.resolve()
            out.mkdir()
            dump(out / "preflight.json", proof)
            results = {}
            try:
                schedule = "AB" if args.mode == "nsys" else "ABBA"
                execute = capture if args.mode == "nsys" else reader
                for index, arm in enumerate(schedule):
                    case = out / (arm if args.mode == "nsys" else f"{index:02}-{arm}")
                    case.mkdir()
                    results[case.name] = execute(case, work / arm, commands[arm], arm)
                summary = ({"scope": "diagnostic profilé, aucune qualification débit", "arms": results}
                           if args.mode == "nsys" else decide_abba(list(results.values())))
                dump(out / "summary.json", summary)
            except Exception as error:
                dump(out / "refusal.json", {"reason": str(error), "completed_arms": list(results)})
                raise


if __name__ == "__main__":
    main()
