"""Contrôle exact de fenêtre sur 620.73.04, puis une seule paire Nsight facultative."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import resource
import runpy
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "n6-fixed"))
import compare as fixed

d = fixed.d
WINDOW = d.ROOT / "reports/tfix-window-n2-20261130"
CANDIDATE = WINDOW / "candidate"
HISTORICAL = WINDOW / "gpu-local-cold-desktop-20261130"
COLD = CANDIDATE / "gpu-cold-20261130"
GATE = d.ROOT / "reports/nvidia-stack-upgrade-20261130/gmfss-ifnet-gridnet-split/run.py"
DRIVER = "620.73.04"
NSYS = "/usr/bin/nsys"
MIB = 1 << 20

sys.path.insert(0, str(CANDIDATE))
import cold_reader as reader


def verify_hash(path, digest):
    d.require(d.sha(path) == digest, f"Empreinte inattendue : {path}")


def preflight(fixtures, trace):
    rows, plans, runtime, archived, proof = fixed.preflight()
    d.require(d.verify_runtime() == runtime, "Runtime différent des archives de la tête")
    d.require(len(rows) == len(archived) == 3, "Matrice de parité archivée incomplète")
    fixture_manifest = WINDOW / "fixture-manifest.json"
    verify_hash(fixture_manifest, "55c6583b7abc3e39304ca9babab65db711ede140f5714775dc3298fe27cc1234")
    verify_hash(fixtures / "manifest.json", d.sha(fixture_manifest))
    fixture_rows = d.read_json(fixture_manifest)["windows"]
    d.require([row["first"] for row in fixture_rows] == [2, 13], "Fenêtres attendues : 002 et 013")
    for row in fixture_rows:
        for name, file in row["files"].items():
            path = fixtures / name
            d.require(path.stat().st_size == file["bytes"], f"Taille de fixture inattendue : {path}")
            verify_hash(path, file["sha256"])

    archived_cmd = shlex.split((HISTORICAL / "command.sh").read_text())
    executable_and_plans = [Path(p) for p in archived_cmd[:7]]
    d.require(len(archived_cmd) == 10 and executable_and_plans[0] == WINDOW / "window" and
              archived_cmd[-1] == "--desktop-diagnostic", "Commande de fenêtre archivée inattendue")
    for path, digest in zip(executable_and_plans, (
        "273986e541a1f70fb4d66a569830a5af7a9f6cbcd1bac5dcf0c94ee5a7e42b51",
        "7bba9887c722616eab1942e42cc22b95901065038c3effdf53d4f195c8248c81",
        "6598ae5df100747fb10fe70694b152513915069f0eb36d841ef38e29d83d82f7",
        "d872ce071306f36fb6c10e1ed8567f9f6712e84f0f9bae1a8397be79e403972d",
        "123d8500c6f7b6027b79002510b00afdebbe0bde9821c65a7b08796ef94ea966",
        "c7e0a946af407d6da28dd5eaeb3a846ba0e9eeb8554af5855c4f4a889997d06b",
        "c1ef63345e431e7cc2a9667d2caeb0b78370ecaef5752eb499c087a2c65088c1",
    ), strict=True):
        verify_hash(path, digest)
    loader = subprocess.check_output(["ldd", executable_and_plans[0]], env=d.runtime_env(), text=True)
    d.require(f"libnvinfer.so.11 => {d.STAGE}/libnvinfer.so.11" in loader and "not found" not in loader,
              "Le probe fenêtre ne charge pas le runtime attendu")

    result = {"driver": DRIVER, "window": list(map(str, executable_and_plans)),
              "archived_head_sha": {n: p["sha"] for n, p in plans.items()}, "head_proof": proof,
              "fixture_sha": d.sha(fixture_manifest), "runtime": runtime}
    if trace:
        for path, digest in (
            (CANDIDATE / "relink/manifest.json", "7722143f9a0f4743aa1f1e4f6e5dee96744f754f93bb4ffc6502c2cc596669c0"),
            (reader.old / "warm.command.json", "b3275a310b177ab1ad6876574304c7820c34d76e779acd4d2eb0a3f96ec33f91"),
            (COLD / "result.json", "84fc60ed5c24bd9b7cc76086daf2d70beae63a817dd0c569722971d36e5b48c7"),
            (COLD / "after-plans.json", "930cbf9eb71942ab88f08ae49a2aef62fdbac430e8b010e2502d8828c8e699f8"),
        ):
            verify_hash(path, digest)
        # Le seul chemin scratch du contrôle existant est rétabli vers la fixture vérifiée ci-dessus.
        reader.fixture_dir = fixtures
        receipt, command = reader.check_preconditions()
        expected = {"A": command["cache_before"], "B": d.read_json(COLD / "after-plans.json")}
        extra, = expected["B"].keys() - expected["A"].keys()
        local = d.read_json(COLD / "result.json")
        d.require(local["cold_local"] and local["independent_window_exact"] and local["native_N2_selected"] and
                  len(expected["A"]) == 11 and len(expected["B"]) == 12 and
                  all(expected["B"][key] == value for key, value in expected["A"].items()) and
                  extra == local["new_plan"] and executable_and_plans[-1] == COLD / extra and
                  expected["B"][extra] == local["sha256"], "Identité des caches lecteur différente")
        version = subprocess.check_output([NSYS, "--version"], text=True).strip()
        d.require("2026.5.2.323-265239015215v0" in version, "Version Nsight inattendue")
        result["reader"] = {"receipt": receipt, "command": command, "expected": expected,
                            "extra": extra, "nsys": version}
    return result


def gpu_snapshot(out, stage):
    data = d.telemetry()
    (out / f"gpu-{stage}.csv").write_text(data)
    row, = csv.DictReader(data.splitlines(), skipinitialspace=True)
    d.require(row["driver_version"] == DRIVER, "Pilote hors du périmètre de cette reprise")


def bounded_trace(argv, env, log, raw):
    def limit_file():
        resource.setrlimit(resource.RLIMIT_FSIZE, (128 * MIB, 128 * MIB))

    with log.open("x") as stream:
        process = subprocess.Popen(argv, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True, preexec_fn=limit_file)
        deadline = time.monotonic() + 50
        try:
            while process.poll() is None:
                size = sum(path.stat().st_size for path in raw.rglob("*") if path.is_file())
                d.require(size <= 512 * MIB and time.monotonic() < deadline,
                          "Limite du diagnostic Nsight atteinte")
                time.sleep(0.25)
            d.require(process.returncode == 0, f"Nsight refusé, code {process.returncode}")
            d.require(sum(path.stat().st_size for path in raw.rglob("*") if path.is_file()) <= 512 * MIB,
                      "Taille finale des traces excessive")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)


def trace_pair(out, info):
    d.require(shutil.disk_usage("/dev/shm").free >= 768 * MIB, "Espace RAM insuffisant pour les traces")
    work = Path(tempfile.mkdtemp(prefix="kirari-tfix-n2-nsys.", dir="/dev/shm"))
    raw = work / "traces"
    raw.mkdir()
    d.write(out / "trace-path.json", {"directory": str(raw)})
    extras = info["extra"]
    gate = runpy.run_path(str(GATE))["require_graphics_diagnostic"]
    sys.path.insert(0, str(d.ROOT / "tools/bench"))
    from nvidia_ablation_e2e import presentation_evidence

    for arm in "AB":
        arm_out = out / f"arm-{arm}"
        arm_out.mkdir()
        profile = reader.prepare_profile(work, arm, info["command"])
        engines = profile / "cache/kirari/engines"
        if arm == "B":
            for suffix in ("", ".sha256"):
                shutil.copy2(COLD / (extras + suffix), engines / (extras + suffix))
            d.require((engines / (extras + ".sha256")).read_text().split()[0] ==
                      info["expected"][arm][extras], "Reçu N2 différent")
        expected = info["expected"][arm]
        d.require(reader.plans(engines) == expected, "Cache lecteur incomplet")
        stage = Path(info["receipt"]["arms"][arm]["stage"])
        replacements = {"--seconds=": "6", "--data-dir=": str(profile / "settings"),
                        "--stats=": str(arm_out / "player.tsv"), "--bench-out=": str(arm_out / "player.toml")}
        argv = [str(stage / "kirari"), *info["command"]["argv"][1:]]
        for flag, value in replacements.items():
            index, = (i for i, word in enumerate(argv) if word.startswith(flag))
            argv[index] = flag + value
        d.require("--trt-cache-only" in argv and "--present=wayland" in argv, "Route lecteur inattendue")
        d.write(arm_out / "desktop-before.json", gate())
        gpu_snapshot(arm_out, "before")
        env = reader.environment(profile, stage, arm_out)
        env.pop("LD_AUDIT", None)
        prefix = raw / f"arm-{arm}"
        command = [NSYS, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                   "--cuda-graph-trace=node", "--delay=4", "--duration=6", "--kill=none",
                   "--force-overwrite=false", f"--output={prefix}", "--", *argv]
        d.write(arm_out / "command.json", command)
        bounded_trace(command, env, arm_out / "player.log", raw)
        output = prefix.with_suffix(".nsys-rep")
        d.require(output.is_file() and 0 < output.stat().st_size <= 128 * MIB, "Trace manquante ou trop grande")
        d.require(reader.plans(engines) == expected, "Plans modifiés par la lecture")
        log = (arm_out / "player.log").read_text(errors="replace")
        d.require("plans en cache uniquement, constructeur désactivé" in log and "construction de aji-v3-" not in log and
                  ("N2 série retenue" in log) == (arm == "B") and "stabilisation temporelle light fusionnée" in log and
                  "RIFE fusionné chargé" in log and "RIFE natif repris du verdict gardé" in log and
                  "SPAN FP16 : Winograd vertical retenu," in log and
                  not re.search(r"DeviceLost|lecture sans elle|Vulkan à la place", log, re.I),
                  "Route lecteur ou garde N2 incorrecte")
        traces = list(arm_out.glob("loader.*"))
        d.require(any(f"calling init: {stage}/kirari_backend_tensorrt.so" in
                      p.read_text(errors="replace") for p in traces), "Module TensorRT effectif non attesté")
        presentation = presentation_evidence(str(arm_out / "player"))
        d.require(not presentation["validation"] and presentation["feedback"] > 0, "Présentation invalide")
        presentation.pop("confirmed_pts", None)
        d.write(arm_out / "result.json", {"trace": str(output), "sha256": d.sha(output),
                                         "presentation": presentation})
        gpu_snapshot(arm_out, "after")
        d.write(arm_out / "desktop-after.json", gate())
    return {"size_bytes": sum(p.stat().st_size for p in raw.rglob("*") if p.is_file()),
            "path": str(raw), "performance_verdict": "diagnostic uniquement"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--trace-pair", action="store_true")
    parser.add_argument("--local-authorized", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    fixtures = args.fixtures.resolve()
    proof = preflight(fixtures, args.trace_pair)
    if not args.local_authorized:
        print(json.dumps(proof, indent=2))
        return
    d.require(args.output is not None, "Sortie réservée requise")
    out = args.output.resolve()
    d.require(out.parent == HERE and not out.exists(), "Sortie neuve sous partitions-head-n2 requise")
    d.assert_lock()
    d.guard(out.parent)
    for name in ("nsys", "ncu"):
        d.require(subprocess.run(["pgrep", "-x", name], capture_output=True).returncode == 1,
                  f"Processus concurrent : {name}")
    out.mkdir(mode=0o700)
    result = {"complete": False, "quality_green": False, "proof": proof}
    try:
        gpu_snapshot(out, "before")
        d.invoke([*proof["window"], fixtures, out / "raw"], out, "window", out.parent, timeout=60)
        with (out / "oracle.json").open("x") as stream:
            subprocess.run([sys.executable, "-B", WINDOW / "fixtures.py", fixtures, "--verify", out / "raw"],
                           stdout=stream, timeout=30, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        result["quality_green"] = True
        gpu_snapshot(out, "after-quality")
        d.require(d.verify_runtime() == proof["runtime"], "Runtime différent après le contrôle")
        d.write(out / "decision.json", result)
        if args.trace_pair:
            result["trace"] = trace_pair(out, proof["reader"])
        result["complete"] = True
    except Exception as error:
        result["error"] = repr(error)
        raise
    finally:
        d.write(out / "decision.json", result)


if __name__ == "__main__":
    main()
