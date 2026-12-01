#!/usr/bin/env python3
"""Prépare un témoin CUDA RIFE sans ouvrir de périphérique ni construire de plan."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PRODUCTION = ROOT / "build/chantier-nvidia/graph-recipe-probe/production-v2"
UPGRADE = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
STAGE = UPGRADE / "cert-exact-stage/stage"
PROFILE = PRODUCTION / "profile/profil/.cache/kirari"
FIXTURE = ROOT / "build/kirari-bake/rife-motion-fixture/both.f16"
PAIR_SHA = "31d9093da3c9696c53942f65540cea85e937ea83070bba6bb087874a48607cc7"
UUID = "734b8f770247bd1e82eb5a94bb031e31"
STEM = "rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def prepare(out, capture_b4_module=None):
    link = json.loads((PRODUCTION / "link.json").read_text())
    module = STAGE / "kirari_backend_tensorrt.so"
    margin = ROOT / "reports/portabilite-kirari-20261130/graph-recipe-probe/rife-replay/rife-425-replay-v1.json"
    inventory = json.loads(margin.read_text())
    manifest = PROFILE / "modeles" / f"{STEM}-motion.rifefused"
    require(sha(module) == link["baseline_sha256"] and inventory["cuda_module_sha256"] == link["instrumented_sha256"],
            "module NVIDIA différent du reçu de capture")
    require(sha(FIXTURE) == PAIR_SHA and FIXTURE.stat().st_size == 11 * 1088 * 1920 * 2, "paire Nia différente")
    require(sha(manifest) == inventory["split_manifest_sha256"], "manifeste RIFE différent")

    player_log = (PRODUCTION / "lecture-1/nvidia/settings/kirari.log").read_text()
    engine_source = PROFILE / "engines"
    verdict_source = engine_source / "rife-natif-349a53a65dbc386e.verdict"
    verdict = verdict_source.read_text().splitlines()
    require(verdict[0] == "kirari-rife-natif-verdict 3" and
            verdict[1:3] == ["options 4 0 0 0 3 1", "fused_end 1"], "verdict natif différent")
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=False)
    plans = {}
    for role in ("encode", "bloc0", "bloc1", "bloc2", "bloc3", "bloc4"):
        names = re.findall(rf"{re.escape(STEM)}-{role} .*moteur en cache (aji-v3-[0-9a-f]{{64}}\.engine)", player_log)
        require(len(names) == 1, f"plan de capture ambigu pour {role}")
        name, = names
        plan = engine_source / name
        sidecar = engine_source / f"{name}.sha256"
        expect = sidecar.read_text().split()[0]
        require(sha(plan) == expect, f"plan modifié pour {role}")
        (cache / name).symlink_to(plan)
        shutil.copy2(sidecar, cache / sidecar.name)
        plans[role] = {"name": name, "sha256": expect}
    shutil.copy2(verdict_source, cache / verdict_source.name)
    key = "rife-fused:1088x1920:motion:8,8,4,2,1:" + ",".join(plan["name"] for plan in plans.values())

    boundary, = set(re.findall(r"KIRARI_BOUNDARY_HASH=(0x[0-9a-f]+ULL)", (UPGRADE / "build/build.ninja").read_text()))
    exe = out / "replay"
    subprocess.run(["c++", "-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Wshadow", "-Wconversion",
                    "-Wsign-conversion", "-Werror", "-Wno-missing-field-initializers", f"-DKIRARI_BOUNDARY_HASH={boundary}",
                    "-I", str(UPGRADE / "src/src"), "-isystem", "/opt/cuda/include", str(HERE / "replay.cpp"),
                    "-ldl", "-o", str(exe)], check=True)
    abi = subprocess.check_output([str(exe), "--cpu-abi"], text=True).strip()
    require(abi == "abi=66 layout=13240038752337331166", "ABI compilée différente")

    target_module = module if capture_b4_module is None else capture_b4_module.resolve(strict=True)
    argv = [str(exe), str(target_module), str(cache), str(manifest), key, str(FIXTURE),
            str(out / ("nia-cuda" if capture_b4_module is None else "nia-b4-native")), UUID]
    if capture_b4_module is not None:
        argv.append("--capture-b4")
    command = out / "run.sh"
    command.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" +
                       f"export LD_LIBRARY_PATH={shlex.quote(str(STAGE))}\n" +
                       "exec " + shlex.join(argv) + "\n")
    receipt = {"scope": "préparation CPU sans appel CUDA", "abi": abi, "module": str(target_module),
               "module_sha256": link["baseline_sha256"], "capture_module_sha256": link["instrumented_sha256"],
               "fixture": str(FIXTURE), "fixture_sha256": PAIR_SHA, "manifest_sha256": sha(manifest),
               "rife_native_verdict_sha256": sha(verdict_source), "plans": plans,
               "gpu_uuid": UUID, "artifact_key": key, "command": str(command)}
    if capture_b4_module is not None:
        receipt["module_sha256"] = sha(target_module)
        receipt["baseline_module_sha256"] = link["baseline_sha256"]
    (out / "receipts-cpu.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(abi)
    print(command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capture-b4-module", type=Path)
    args = parser.parse_args()
    prepare(args.out.resolve(), args.capture_b4_module)
