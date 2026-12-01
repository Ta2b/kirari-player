#!/usr/bin/env python3
"""Prépare sur CPU puis compare trois convolutions résidentes Vulkan C64 a32."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[2]
ROOT = HERE.parents[4]
QUAL = REPORT / "slang-cubecl" / "span-qualification"
WINO = QUAL.parent / "fp16" / "vertical-wino"
sys.path[:0] = [str(QUAL), str(WINO), str(HERE.parent)]
from oracle import fixture, sha
from run_perf import read_times, stats
from run_quality import numeric, snapshot
from vertical_parity import pack_weights

WIDTH, HEIGHT, CHANNELS = 960, 540, 64
OUTPUT_BYTES = WIDTH * HEIGHT * CHANNELS * 2
HALO, N4, NEW = "halo-4x8", "vertical-n4", "vertical-32x4"
GRIDS = {HALO: [60, 17], N4: [60, 68], NEW: [30, 135]}
SHADERS = {
    HALO: (WINO / "glsl-halo-stock-real.spv", "f1628fdba8261d38f0bf37a571a5ddcf45bc00d555831ecc26b5b87bacdcc88e"),
    N4: (WINO / "vertical-n4-glslc.spv", "b3065dfea05add64d53b6034e146bc48a26e0eb89d13c78b40ee1a24c3b6daab"),
}
HISTORICAL = WINO / "gpu-real-20261130"
EVIDENCE = {
    HISTORICAL / "summary.json": "6915744223d6772039ba1e2c40a1240636f0992f569254ee06992f6020f78d45",
    HISTORICAL / "real-actual" / "fixture.json": "5572adf596298f59a1029e5d842b92b77a5c030b8ceaa0a7e9b90d2788f14a72",
}
REPS = 12


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(path):
    return json.loads(path.read_text())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def verify_hashes(files):
    for path, digest in files.items():
        need(sha(path) == digest, f"empreinte différente pour {path}")


def historical():
    verify_hashes(EVIDENCE)
    quality = load(HISTORICAL / "summary.json")
    need(quality["complete"] and not quality["timing"], "qualification archivée absente")
    actual = {r["arm"]: r for r in quality["records"] if r["kind"] == "actual" and r["shape"] == "real"}
    need(all(actual[a]["complete"] for a in ("direct", N4)), "témoins historiques hors garde")
    fixture_manifest = load(HISTORICAL / "real-actual" / "fixture.json")
    need(fixture_manifest["shape"] == [HEIGHT, WIDTH, CHANNELS], "dimensions de qualification")
    reference = {HALO: actual["direct"]["output_sha256"], N4: actual[N4]["output_sha256"]}
    return fixture_manifest, reference


def preflight(work):
    fixture_manifest, reference = historical()
    plan = load(work / "plan.json")
    verify_hashes({Path(p): digest for p, digest in plan["files"].items()})
    verify_hashes({Path(p): digest for p, digest in SHADERS.values()})
    verify_hashes({work / "fixture" / p: digest for p, digest in fixture_manifest["sha256"].items()})
    shaders = {arm: p for arm, (p, _) in SHADERS.items()} | {NEW: work / "vertical-32x4.spv"}
    for arm, shader in shaders.items():
        output = subprocess.check_output([work / "probe", "check", arm, shader, work / "fixture"], text=True, timeout=10)
        grid = [int(x) for x in output.splitlines()[0].split("\t")[1:]]
        need(grid == GRIDS[arm], f"grille différente pour {arm}")
    print("Prévol CPU PASS : fixture 540 × 960 C64 et trois plans authentifiés", flush=True)
    return shaders, reference


def prepare(work, headers):
    expected, _ = historical()
    work.mkdir(parents=True)
    source = HERE.parent / "span_vertical_relu.comp"
    generated = work / "vertical-32x4.spv"
    shader_command = ["glslangValidator", "-V", "--target-env", "vulkan1.2", "-Os", "-DSPAN_CHANNELS=64",
                      "-o", str(generated), str(source)]
    validate_command = ["spirv-val", "--target-env", "vulkan1.2", str(generated)]
    deps = work / "probe.d"
    build_command = ["g++", "-std=c++23", "-O2", "-DNDEBUG", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                     "-Wno-missing-field-initializers", "-MMD", "-MF", str(deps), "-I" + str(ROOT / "src"),
                     "-I" + str(headers), str(HERE / "probe.cpp"), "-l:libvulkan.so.1", "-o", str(work / "probe")]
    commands = [shader_command, validate_command, build_command]
    for command in commands:
        subprocess.run(command, check=True, timeout=45)
    for path, digest in SHADERS.values():
        subprocess.run(["spirv-val", "--target-env", "vulkan1.2", path], check=True, timeout=10)
        verify_hashes({path: digest})

    actual = fixture(work / "fixture", WIDTH, HEIGHT, "actual")
    need(actual["sha256"] == expected["sha256"], "fixture générée différente de la qualification")
    packed = np.fromfile(work / "fixture" / "packed-direct.f16", dtype="<f2").reshape(3, 3, 64, 64)
    transformed = pack_weights(packed.transpose(3, 2, 0, 1))
    original = np.fromfile(work / "fixture" / "packed-vertical.f16", dtype="<f2")
    need(np.array_equal(transformed.ravel().view("<u2"), original.view("<u2")), "packing 32 × 4 différent")

    asm = subprocess.check_output(["spirv-dis", generated], text=True, timeout=10)
    need("LocalSize 128 1 1" in asm and asm.count("OpCooperativeMatrixMulAddKHR") == 4,
         "géométrie ou quatre accumulations absentes du module")
    (work / "vertical-32x4.spvasm").write_text(asm)
    samples = work / "fixture" / "vertical.ref.f16"
    smoke = numeric(samples, samples, NEW, WIDTH, HEIGHT)
    need(smoke["n"] == OUTPUT_BYTES // 2 and smoke["breaches"] == 0 and smoke["different_codes"] == 0,
         "le contrôle numérique ne relit pas sa référence exacte")
    paths = [source, Path(__file__), work / "probe", generated]
    paths.extend(Path(p) for p in deps.read_text().split(":", 1)[1].replace("\\\n", " ").split())
    dump(work / "plan.json", {"gpu": False, "shape_hwc": [HEIGHT, WIDTH, CHANNELS], "grids": GRIDS,
                              "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                              "commands": commands, "files": {str(p): sha(p) for p in paths}, "cpu_oracle_selfcheck": smoke,
                              "fixture_sha256": actual["sha256"]})
    preflight(work)


def validate(raw, work):
    need(raw.stat().st_size == OUTPUT_BYTES, "sortie de taille différente")
    m = numeric(raw, work / "fixture" / "vertical.ref.f16", NEW, WIDTH, HEIGHT)
    need(m["n"] == OUTPUT_BYTES // 2 and m["breaches"] == 0, f"conformité a32 refusée {m}")
    return m


def compare(records, base):
    phases = {cycle: [r for r in records if r["base"] == base and r["cycle"] == cycle]
              for cycle in ("ABBA", "BAAB")}

    def collect(rows, arm):
        return stats([t for r in rows if r["arm"] == arm for _, t in r["times"]])

    each = {cycle: {arm: collect(rows, arm) for arm in (base, NEW)} for cycle, rows in phases.items()}
    gains = {cycle: 1 - s[NEW]["p50_us"] / s[base]["p50_us"] for cycle, s in each.items()}
    aggregate = {arm: collect(phases["ABBA"] + phases["BAAB"], arm) for arm in (base, NEW)}
    p95_change = aggregate[NEW]["p95_us"] / aggregate[base]["p95_us"] - 1
    return {"by_cycle": each, "aggregate": aggregate, "p50_gain_by_cycle": gains, "p95_change": p95_change,
            "admitted": all(g >= 0.05 for g in gains.values()) and p95_change <= 0.02}


def campaign(work, out, shaders, historical_hashes):
    targets = (Path("/run/user/1000/kirari-banc-zml-1000.lock"), ROOT / "build/chantier-nvidia/rtx.lock")
    with targets[0].open("rb") as l1, targets[1].open("rb") as l2:
        for lock in (l1, l2):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir()
        snapshot(out / "gpu-before.csv")
        cache = work / "cache"
        cache.mkdir(exist_ok=True)
        icd = "/usr/share/vulkan/icd.d/nvidia_icd.json"
        env = {**os.environ, "VK_ICD_FILENAMES": icd, "VK_DRIVER_FILES": icd, "XDG_CACHE_HOME": str(cache),
               "__GL_SHADER_DISK_CACHE_PATH": str(cache), "OPENBLAS_NUM_THREADS": "1"}
        report = {"complete": False, "plan_sha256": sha(work / "plan.json"), "quality": [], "records": []}
        summary = out / "summary.json"
        raw = out / "one-output.f16"

        def cell(arm, base, cycle, reps, expected=None):
            quality = cycle == "quality"
            rows = report["quality" if quality else "records"]
            record = {"base": base, "cycle": cycle, "arm": arm, "complete": False}
            log = out / f"{cycle}-{len(rows):02d}-{arm}"
            log.mkdir()
            command = [work / "probe", "run", arm, shaders[arm], work / "fixture", raw, str(reps)]
            dump(log / "command.json", [str(p) for p in command])
            snapshot(log / "gpu-before.csv")
            try:
                with (log / "run.log").open("x") as output:
                    result = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT, timeout=90)
                record["exitcode"] = result.returncode
                need(result.returncode == 0 and raw.stat().st_size == OUTPUT_BYTES, f"exécution refusée {log}")
                record["output_sha256"] = sha(raw)
                if expected:
                    need(record["output_sha256"] == expected, f"sortie différente de la qualité {log}")
                if quality and arm == NEW:
                    record["numeric"] = validate(raw, work)
                if not quality:
                    record["times"], _ = read_times(log / "run.log", reps, False, 1)
                raw.unlink()
                record["complete"] = True
                return record["output_sha256"]
            finally:
                rows.append(record)
                dump(summary, report)
                snapshot(log / "gpu-after.csv")

        try:
            for arm, digest in historical_hashes.items():
                cell(arm, None, "quality", 1, digest)
            new_hash = cell(NEW, None, "quality", 1)
            cell(NEW, None, "quality", 1, new_hash)
            hashes = historical_hashes | {NEW: new_hash}
            for base in (HALO, N4):
                for cycle, order in (("ABBA", (base, NEW, NEW, base)), ("BAAB", (NEW, base, base, NEW))):
                    for arm in order:
                        cell(arm, base, cycle, REPS, hashes[arm])
            report["comparisons"] = {base: compare(report["records"], base) for base in (HALO, N4)}
            report["admitted"] = all(r["admitted"] for r in report["comparisons"].values())
            report["complete"] = True
            dump(summary, report)
        finally:
            snapshot(out / "gpu-after.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "preflight", "run"))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--headers", default=Path("/home/ta2b/ajp-deps/include"), type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--local-authorized", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.phase == "prepare":
        prepare(work, args.headers.resolve())
    else:
        if args.phase == "run" and (not args.local_authorized or not args.out):
            parser.error("run exige --local-authorized et --out")
        shaders, references = preflight(work)
        if args.phase == "run":
            campaign(work, args.out.resolve(), shaders, references)
