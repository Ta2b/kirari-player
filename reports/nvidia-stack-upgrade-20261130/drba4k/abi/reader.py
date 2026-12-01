"""Vraie lecture DRBA 4K certifiée 11.5, fixture Ed25519 privée, aucun constructeur ni release."""
import argparse
import fcntl
import json
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path("/home/ta2b/Documents/Ultimate-Anime-VideoPlayer")
sys.path.insert(0, str(ROOT / "tools/bench"))
from nvidia_prebuilt_e2e import (configuration, consumer_bin, essai_exclusif, first_frame,
                                 player_environment, player_run, prepared, sha, write_json)
from nvidia_prebuilt_reuse import cache_identity, IMPORTED

UPGRADE = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
FIXTURE = Path("/tmp/kirari-115-cert-fixture-20261130")
RUNTIME = UPGRADE / "runtime-exact"
STAGE = UPGRADE / "cert-exact-stage/stage"
SOURCE = Path("/tmp/kirari-drba4k-prewarm-20261129/source-4k.mkv")
LOCAL = "aji-v3-7148e939e312b729e8ac7f6459d72cbeca44cd2b329c87fef57d15d2b8f4ebd2.engine"
PORTABLE = "kirari-prebuilt-v1-e0fcb9ce3e81e64c2bd9a76f6790749999bf71db0162bc6aaf75b95beca5d45d.engine"
PLAN = "17d405f5e76b44230be004cf35e8d0a61c11d4f3ed356d849ec391fe6ef4104d"
MODEL = "33943bec3fbaf2624673a7311e2ec52a300f2d5dd6e24c2a8ca0e0cee9764648"
MODULE = "bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4"
WHEEL = "cb9bfff609c289d349c4782dedd16d38f4bb5417c444c62acba45ba80fb99268"
SIZE = 12_015_780
MATRIX = ("signed", "warm", "absent", "bad-signature", "bad-plan", "revoked")


def need(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def check_digest(path, expected):
    need(path.is_file() and sha(path) == expected, f"identité inattendue : {path}")


def verify(bundle):
    work, metadata, _ = prepared(FIXTURE)  # uniquement la clé de test déjà créée, jamais les clés de release
    need(bundle.resolve(strict=True).is_relative_to(work), "bundle hors fixture privée")
    check_digest(work / "producer-bin/kirari_backend_tensorrt.so", MODULE)
    check_digest(RUNTIME / "libnvinfer.so.11", WHEEL)
    lock = UPGRADE / "src/tools/release/nvidia-vendor/tensorrt-linux-x64.lock"
    check_digest(lock, "ba55be0fefb0ed27eb4268f5b75a80e0bd4c7401edd481f6db115d276c2dd95e")
    entries = tomllib.loads(lock.read_text())["vendor_file"]
    selected = [entry for entry in entries if entry.get("arch", "") in ("", "sm89")]
    need(len(selected) == 8, "inventaire runtime incomplet")
    for entry in selected:
        path = RUNTIME / entry["name"]
        check_digest(path, entry["sha256"])
        need(path.stat().st_size == entry["size"], f"taille runtime inattendue : {path}")
    check_digest(SOURCE, "532a3d7cf0317910e26d95b32cf03f4f9ecbc7e9c48f5ad27d4502dfd367ae4c")
    models = STAGE / "models"
    check_digest(models / "rife/distil_drba_v2_lite_s05.onnx",
                 "2a254537b573ff5777d7fe62336818c850313db8ab8b8e896ba496e06e5ea648")
    check_digest(models / "rife/rife_v4.22_lite.onnx",
                 "8b30b93ef8ab0b3cd1bb8905ad8b911eb887ff4b2900558eb1914d99568e2ca5")
    manifest = tomllib.loads((bundle / "plans.toml").read_text(encoding="ascii"))
    need(manifest["tag"] == metadata["tag"], "tag fixture incompatible")
    need(manifest["plan"] == [{"name": PORTABLE, "sha256": PLAN, "size": SIZE}], "bundle DRBA inattendu")
    need((bundle / "plans.toml.sig").is_file(), "signature fixture absente")
    check_digest(bundle / PORTABLE, PLAN)
    need((bundle / PORTABLE).stat().st_size == SIZE, "taille plan inattendue")
    print(f"CPU_PROOF=OK MODULE={MODULE} PLAN={PLAN} TAG={metadata['tag']}", flush=True)
    return work, metadata


def setup(case, mode):
    settings = case / f"settings-{mode}"
    configuration(settings, "tensorrt")
    path = settings / "play.toml"
    text = path.read_text().replace("upscale = true", "upscale = false")
    text = text.replace('span_precision = "balanced"', 'span_precision = "balanced"\ntemporal_fix = "off"')
    text = text.replace("smooth_motion = false", "smooth_motion = false\ndrba_fused = false\n"
                        'motion_720p = false\npair_scale = false\nmotion_precision = "balanced"')
    text += '\n[updates]\nmode = "never"\n'
    path.write_text(text)
    reading = tomllib.loads(text)
    need(reading["grade"]["enabled"] is False and reading["image"]["upscale"] is False,
         "grade ou upscale non désactivé")
    return settings


def stage_consumer(work, metadata, bundle, prefix, mode):
    stage_name = f"{prefix}-{mode}"
    case = work / "runs" / stage_name
    case.mkdir(parents=True, mode=0o700)
    altered = {"bad-plan": "plan", "bad-signature": "signature"}.get(mode)
    bindir = consumer_bin(work, stage_name, metadata, None if mode in ("absent", "warm") else bundle,
                          altered, PORTABLE if mode == "bad-plan" else None)
    (bindir / "models").symlink_to(STAGE / "models", target_is_directory=True)
    if (STAGE / "luts").is_dir():
        (bindir / "luts").symlink_to(STAGE / "luts", target_is_directory=True)
    need(not (bindir / "trtexec").exists() and not (bindir / "trtexec").is_symlink(), "builder présent")
    check_digest(bindir / "kirari_backend_tensorrt.so", MODULE)
    if mode == "warm":
        case = work / "runs" / f"{prefix}-signed"
        need((case / "signed.result.json").is_file(), "test signé froid absent")
    return case, bindir


def play(case, mode, bindir, metadata, normal, timeout):
    positive = mode in ("signed", "warm")
    env = player_environment(case)
    env.pop("LD_PRELOAD", None)
    env["LD_LIBRARY_PATH"] = str(RUNTIME)
    if mode == "revoked":
        state = Path(env["XDG_DATA_HOME"]) / "kirari/update.toml"
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(f'revoked_keys = ["{metadata["public_key"]}"]\n', encoding="ascii")
    cache = Path(env["XDG_CACHE_HOME"]) / "kirari/engines"
    cache.mkdir(parents=True, exist_ok=True)
    before = cache_identity(cache)
    need((set(before) == {LOCAL} if mode == "warm" else not before), "cache initial inattendu")
    stats, log, bench = (case / f"{mode}.{ext}" for ext in ("tsv", "log", "toml"))
    command = [str(bindir / "kirari"), "play", str(SOURCE), "--debug", "--mute", "--no-resume", "--no-upscale",
               "--no-span-native", "--no-span-reuse", "--no-span-tiles", "--no-scene-map", "--sdr",
               "--window=1280x720", "--present=wayland", "--work-height=2160", "--start=0.0", "--seconds=2.5",
               "--motion=drba", "--rife=2", f'--rife-model={STAGE / "models/rife/rife_v4.22_lite.onnx"}',
               f"--data-dir={setup(case, mode)}", f"--stats={stats}"]
    if positive:
        command.append(f"--bench-out={bench}")
    if not normal:
        command.append("--trt-cache-only")
    write_json(case / f"{mode}.command.json", {"argv": command, "LD_LIBRARY_PATH": str(RUNTIME),
                                              "profile": env["HOME"], "grade": False})
    with essai_exclusif(), (ROOT / "build/chantier-nvidia/rtx.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for process in ("kirari", "trtexec", "nvcc"):
            need(subprocess.run(["pgrep", "-x", process], stdout=subprocess.DEVNULL).returncode == 1,
                 f"processus GPU actif : {process}")
        start = time.monotonic_ns() // 1000
        player_run(command, log, timeout, env)
        end = time.monotonic_ns() // 1000
    result = first_frame(stats, start, end)
    text = log.read_text(errors="replace")
    after = cache_identity(cache)
    result.update(imported=sorted(set(IMPORTED.findall(text))), cache_before=before, cache_after=after,
                  grade=False, runtime_wheel=WHEEL)
    if bench.exists():
        with bench.open("rb") as file:
            result["bench"] = tomllib.load(file)
    write_json(case / f"{mode}.result.json", result)
    need("construction de aji-v3-" not in text and not list(cache.glob("*.build.log")),
         f"constructeur lancé : {log}")
    if not normal:
        need("constructeur désactivé" in text, "mode cache-only non confirmé")
    need(f"SHA-256 {WHEEL}" in text, "runtime exact non attesté par le module")
    if positive:
        need(set(after) == {LOCAL} and after[LOCAL] == (SIZE, PLAN), f"cache inattendu : {after}")
        derived = list((cache.parent / "modeles").glob("distil_drba_v2_lite_s05-3840x2176*.onnx"))
        need(len(derived) == 1 and sha(derived[0]) == MODEL, f"graphe dérivé inattendu : {derived}")
        reading = result.get("bench", {})
        need(reading.get("work_height") == 2160 and reading.get("engine", "").lower() == "tensorrt",
             "lecture 4K TensorRT non confirmée")
        need(any(x["name"] == "rôle interpolation" and x["count"] > 0 for x in reading.get("gpu_stage", [])),
             "aucune exécution GPU interpolation")
        need("DistilDRBA ×2" in text and "DistilDRBA ×2 fused" not in text and "RIFE à la place" not in text,
             "mauvaise route DRBA")
        need("tactiques et deux mires certifiées" in text, "garde 11.5 non journalisée")
        if mode == "signed":
            need(result["imported"] == [PORTABLE] and not before, "import signé non confirmé")
        else:
            need(not result["imported"] and before == after and f"moteur en cache {LOCAL}" in text,
                 "reprise locale non confirmée")
    else:
        need(not after and not result["imported"], "plan publié malgré refus")
        need("RIFE à la place" in text or "sans interpolation" in text, "repli de lecture non confirmé")
        marker = {"bad-plan": "SHA-256 du plan préconstruit faux",
                  "bad-signature": "signature du manifeste des plans absente ou fausse",
                  "revoked": "signature du manifeste des plans absente ou fausse",
                  "absent": "plan TensorRT absent ou invalide"}[mode]
        need(marker in text, f"refus attendu absent : {marker}")
    print(json.dumps({k: v for k, v in result.items() if k != "bench"}, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "all", *MATRIX))
    parser.add_argument("--bundle", type=Path, default=FIXTURE / "drba-bundle")
    parser.add_argument("--prefix", default="drba4k115")
    parser.add_argument("--normal", action="store_true", help="ne pas forcer le mode global cache-only")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    need(re.fullmatch(r"[a-zA-Z0-9-]+", args.prefix), "préfixe de fixture invalide")
    work, metadata = verify(args.bundle)
    if args.mode == "verify":
        return
    modes = MATRIX if args.mode == "all" else (args.mode,)
    for mode in modes:
        case, bindir = stage_consumer(work, metadata, args.bundle, args.prefix, mode)
        play(case, mode, bindir, metadata, args.normal, args.timeout)
    print(f"READER_{args.mode.upper()}=OK", flush=True)


if __name__ == "__main__":
    main()
