#!/usr/bin/env python3
"""RC11 publique : fusion GMFSS absente, repli RIFE déjà en cache, sans constructeur."""

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
UP = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
PUBLIC = UP / "rc11-published-linux-smoke-20261130"
GMFSS = UP / "gmfss-seed-local-reader-20261130"
COMBINED = UP / "combined-11.5"
VENDOR = UP / "cert-exact-stage/stage"
MISSING = "aji-v3-a3f258d9b22face054bb4eb412404414d967c6d1a160e101b08c97517cab5c72.engine"
GPU_UUID = "GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31"
DRIVER = "620.73.04"
GPU_NAME = "NVIDIA GeForce RTX 4070 Ti"

sys.path.insert(0, str(ROOT / "reports/nvidia-stack-upgrade-20261130"))
from verify_rc11_linux_receipts import ASSETS, require, sha

sys.path.insert(0, str(ROOT / "tools/bench"))
from nvidia_ablation_e2e import presentation_evidence


def load(path):
    return json.loads(path.read_text())


def dump(path, result):
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


def cache_hashes(folder):
    return {p.name: sha(p) for p in sorted(folder.iterdir())
            if p.name.endswith((".engine", ".engine.sha256", ".cache", ".build.log"))}


def extract_official(archives, work):
    app_name = "kirari-linux-x64.tar.gz"
    module_name = "kirari-engine-tensorrt-linux-x64.tar.gz"
    for name in (app_name, module_name):
        require(sha(archives / name) == ASSETS[name], f"archive publique différente : {name}")
    app = work / "kirari-linux-x64"
    module = work / "module"
    with tarfile.open(archives / app_name, "r:gz") as archive:
        archive.extractall(work, filter="data")
    with tarfile.open(archives / module_name, "r:gz") as archive:
        archive.extractall(module, filter="data")
    binaries = {Path(path).name: digest for digest, path in
                (line.split(None, 1) for line in (PUBLIC / "executables.sha256").read_text().splitlines())}
    for p in (app / "kirari", app / "kirari_backend_vulkan.so", module / "kirari_backend_tensorrt.so"):
        require(sha(p) == binaries[p.name], f"binaire officiel différent : {p.name}")
    installed = app / "kirari_backend_tensorrt.so"
    installed.symlink_to(module / installed.name)
    require(sha(installed) == binaries[installed.name], "module TensorRT non visible du lecteur")
    require(sha(app / "engines.lock") == ASSETS["engines.lock"], "catalogue officiel différent")
    inventory = load(PUBLIC / "asset-inventory.json")
    for name, digest in inventory["vendor"].items():
        if name != "trtexec":
            target = (VENDOR / name).resolve(strict=True)
            require(sha(target) == digest, f"bibliothèque officielle différente : {name}")
            (module / name).symlink_to(target)
    require(not (module / "trtexec").exists() and not (app / "trtexec").exists(), "constructeur inattendu")
    for name, digest in inventory["models"].items():
        if name.startswith("gmfss_fortuna_union_") or name == "rife_v4.25.onnx":
            require(sha(app / "models/rife" / name) == digest, f"modèle public différent : {name}")
    return app, module


def seed_profile(work, command):
    profile = work / "profile"
    cache = profile / "cache/kirari"
    engines, models = cache / "engines", cache / "modeles"
    for path in (engines, models, *(profile / p for p in ("config", "data", "state", "tmp"))):
        path.mkdir(parents=True)
    src_g = GMFSS / "profil/.cache/kirari"
    src_r = COMBINED / "profil/.cache/kirari"
    expected_g = {name: data[1] for name, data in command["plans"].items()}
    require(len(expected_g) == 4 and MISSING in expected_g, "inventaire GMFSS inattendu")
    require(sha(src_g / "engines" / MISSING) == expected_g[MISSING], "fusion témoin absente ou différente")
    expected_r = load(COMBINED / "warm.result.json")["cache_after"]
    log_r = (COMBINED / "warm.log").read_text()
    names_r = set(re.findall(r"rife_v4\.25-fusion3-1088x1920-[^\n]+?moteur en cache (aji-v3-[0-9a-f]{64}\.engine)", log_r))
    require(len(names_r) == 6 and names_r <= expected_r.keys(), "repli RIFE 4.25 incomplet")
    kept = {name: digest for name, digest in expected_g.items() if name != MISSING}
    for source, expected in ((src_g, kept), (src_r, {name: expected_r[name] for name in names_r})):
        for name, digest in expected.items():
            data = source / "engines" / name
            side = data.with_suffix(".engine.sha256")
            require(sha(data) == digest and side.read_text().split()[0] == digest, f"plan témoin différent : {name}")
            shutil.copy2(data, engines / data.name)
            shutil.copy2(side, engines / side.name)
        for item in (source / "modeles").iterdir():
            target = models / item.name
            if target.is_file():
                require(sha(target) == sha(item), f"collision de dérivés : {target.name}")
            else:
                shutil.copy2(item, target)
    aux_cache = list((src_g / "engines").glob("gmfss-mix-*")) + list((src_r / "engines").glob("rife-natif-*.verdict"))
    for item in aux_cache:
        shutil.copy2(item, engines / item.name)
    shutil.copy2(src_g / "shaders.cache", cache / "shaders.cache")
    settings = profile / "settings"
    shutil.copytree(GMFSS / "settings", settings)
    play = settings / "play.toml"
    data, matches = re.subn(r"^install_dir = .+$", f"install_dir = {json.dumps(str(settings / 'moteurs'))}",
                            play.read_text(), flags=re.M)
    parsed = tomllib.loads(data)
    require(matches == 1 and not parsed["grade"]["enabled"] and parsed["updates"]["mode"] == "never",
            "préférences de l’essai inattendues")
    play.write_text(data)
    before = cache_hashes(engines)
    require(len(before) == 18 and all(name + ".sha256" in before for name in (*kept, *names_r)) and
            MISSING not in before, "cache négatif mal formé")
    return profile, before, sorted(names_r)


def validate_run(out, before, engines):
    require(cache_hashes(engines) == before and not (engines / MISSING).exists(), "cache modifié ou plan construit")
    log = (out / "player.log").read_text(errors="replace")
    require(f"TensorRT 110500 sur {GPU_NAME}" in log and "plans en cache uniquement, constructeur désactivé" in log and
            "moteur GMFSS (pair) prêt" in log and
            "RIFE fusionné chargé : 1920×1088, 5 blocs" in log and
            not re.search(r"DeviceLost|construction de aji-v3-|moteur GMFSS \(fusion\) prêt", log),
            "backend, préparation ou repli inattendu")
    require(re.search(r"GMFSS union refusé[^\n]*construction locale désactivée[^\n]*RIFE à la place", log),
            "motif exact du repli GMFSS absent")
    rife = re.search(r"RIFE ×2 : (\d+) paires, (\d+) interpolées", log)
    require(rife is not None and int(rife[2]) > 0, "interpolation de repli non utilisée")
    report = tomllib.loads((out / "player.toml").read_text())
    pres = presentation_evidence(str(out / "player"))
    require(report["engine"] == "tensorrt" and report["rife_model"] == "rife_v4.25.onnx" and
            report["work_height"] == 1080 and not pres["validation"] and pres["coverage"] >= .9 and
            pres["media_span_us"] >= 2_800_000, "présentation RIFE de repli non confirmée")
    pres.pop("confirmed_pts", None)
    return {"fallback": "RIFE 4.25", "interpolations": int(rife[2]), "new_frames": report["new_frames"],
            "dropped": report["dropped"], "missing": report["missing"], "presentation": pres,
            "plans_after": before, "fusion_still_absent": True}


def run_case(out, app, module, profile, command, before):
    argv = list(command["argv"])
    argv[0] = str(app / "kirari")
    replacements = {"--rife-model=": app / "models/rife/rife_v4.25.onnx", "--gmfss-dir=": app / "models/rife",
                    "--data-dir=": profile / "settings", "--stats=": out / "player.tsv",
                    "--bench-out=": out / "player.toml"}
    argv = [next((f"{flag}{path}" for flag, path in replacements.items() if arg.startswith(flag)), arg) for arg in argv]
    require(all(flag in argv for flag in ("--rife=2", "--motion=gmfss", "--trt-cache-only", "--no-upscale")),
            "recette cache seul différente")
    dump(out / "command.json", {"argv": argv, "plans_before": before, "missing_fusion_key": MISSING})
    env = {**os.environ, "LD_LIBRARY_PATH": f"{app / 'lib'}:{module}", "SDL_VIDEODRIVER": "wayland",
           "CUDA_VISIBLE_DEVICES": GPU_UUID, "XDG_CACHE_HOME": str(profile / "cache"),
           "XDG_CONFIG_HOME": str(profile / "config"), "XDG_DATA_HOME": str(profile / "data"),
           "XDG_STATE_HOME": str(profile / "state"), "TMPDIR": str(profile / "tmp")}
    for name in ("LD_PRELOAD", "LD_DEBUG", "LD_DEBUG_OUTPUT"):
        env.pop(name, None)
    with (out / "player.log").open("wb") as stream:
        proc = subprocess.Popen(argv, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            require(proc.wait(timeout=55) == 0, "lecteur en échec, voir player.log")
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
            raise RuntimeError("repli hors délai, voir player.log") from None
    result = validate_run(out, before, profile / "cache/kirari/engines")
    dump(out / "result.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=UP / "rc11-public-recovery-assets")
    p.add_argument("--local-authorized", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    require(args.local_authorized == (args.out is not None), "--out est réservé à la lecture GPU")
    command = load(PUBLIC / "gmfss-warm.command.json")
    source_sha = load(COMBINED / "fixture.json")["sha256"]
    require(sha(Path(command["argv"][2])) == source_sha, "source vidéo différente")
    with tempfile.TemporaryDirectory(prefix="kirari-rc11-gmfss-negative-", dir="/tmp") as work:
        work = Path(work)
        app, module = extract_official(args.assets.resolve(), work)
        profile, before, rife = seed_profile(work, command)
        proof = {"official_assets_sha256": ASSETS, "source_sha256": source_sha,
                 "gmfss_plans": 3, "rife425_plans": rife, "missing_fusion": MISSING}
        if not args.local_authorized:
            print(json.dumps({"scope": "prévol CPU, zéro accès GPU", **proof}, indent=2))
            return
        with Path("/run/user/1000/kirari-banc-zml-1000.lock").open("rb") as lock1, \
                (ROOT / "build/chantier-nvidia/rtx.lock").open("rb") as lock2:
            for lock in (lock1, lock2):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for name in ("kirari", "trtexec", "nsys", "ncu"):
                require(subprocess.run(["pgrep", "-x", name], stdout=subprocess.DEVNULL).returncode == 1,
                        f"processus concurrent {name}")
            out = args.out.resolve()
            out.mkdir()
            dump(out / "preflight.json", proof)
            try:
                gpu = subprocess.check_output(["nvidia-smi", "-i", GPU_UUID, "--query-gpu=uuid,driver_version",
                                               "--format=csv,noheader,nounits"], text=True).strip()
                require(gpu == f"{GPU_UUID}, {DRIVER}", "RTX ou pilote différent")
                run_case(out, app, module, profile, command, before)
            except Exception as error:
                dump(out / "refusal.json", {"reason": str(error)})
                raise


if __name__ == "__main__":
    main()
