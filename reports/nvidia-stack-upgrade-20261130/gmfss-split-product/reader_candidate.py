#!/usr/bin/env python3
"""Test diagnostique du candidat lecteur : fusion IFNet froide, deux plans paire inchangés, puis cache seul."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UP = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
RELINK = UP / "gmfss-flow-product-relink"
RUNTIME = UP / "runtime-exact"
STAGE = UP / "cert-exact-stage/stage"
REFERENCE = UP / "gmfss-signed-reader/profil/.cache/kirari/engines"
MODULE_SHA = "557a22b7196665a1eef3b8816bdafa3d57b8a09bc34c09743ec42c5cdf704b89"
PLAYER_SHA = "3e7b5034fb5a717f0df0b7cc0bef015073074b7e730a24cc7257a3694a78c0f7"
PAIRS = (
    "aji-v3-db84c669d030cd7083ba0d7c65d5c039a67941db2d8ed3fdd6e5cdfc8a4fdfb5.engine",
    "aji-v3-b4e5834c7ec80f28a24868bb572db10e84f1151595f25e73a306e03e476bfa7d.engine",
)
FULL_COLD = False
REQUIRE_COMBO14 = False
REQUIRE_LADDER = False
FOLDED_TAIL_SETTING = None
SOURCE = Path("/home/ta2b/Downloads/[MTBB] Shingeki no Kyojin S1 (BD 1080p)/[MTBB] Shingeki no Kyojin - 01v2 (BD 1080p) [0FE64CCD].mkv")
sys.path.insert(0, str(ROOT / "tools/bench"))
from nvidia_prebuilt_e2e import configuration, essai_exclusif, player_environment, player_run
from nvidia_prebuilt_reuse import cache_identity
from nvidia_gmfss_compare import gpu_telemetry


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(out, phase, with_builder):
    binary = out / ("bin-" + phase)
    binary.mkdir()
    for source, name in (
        (RELINK / "src/app/kirari", "kirari"),
        (RELINK / "src/gpu/cuda/backend/kirari_backend_tensorrt.so", "kirari_backend_tensorrt.so"),
        (UP / "build/src/gpu/vulkan/backend/kirari_backend_vulkan.so", "kirari_backend_vulkan.so"),
    ):
        subprocess.run(["cp", "--reflink=always", "--", str(source), str(binary / name)], check=True)
    for source in RUNTIME.iterdir():
        if source.name != "trtexec" or with_builder:
            (binary / source.name).symlink_to(source.resolve(strict=True))
    for name in ("models", "luts"):
        (binary / name).symlink_to(STAGE / name, target_is_directory=True)
    assert sha(binary / "kirari") == PLAYER_SHA and sha(binary / "kirari_backend_tensorrt.so") == MODULE_SHA
    assert (binary / "trtexec").is_file() == with_builder and not (binary / "prebuilt").exists()
    return binary


def seed_pairs(cache, reflink=True):
    known = cache_identity(REFERENCE)
    for name in PAIRS:
        for leaf in (name, name + ".sha256"):
            subprocess.run(["cp", "--reflink=always" if reflink else "--reflink=auto",
                            "--", str(REFERENCE / leaf), str(cache / leaf)], check=True)
    assert cache_identity(cache) == {k: known[k] for k in PAIRS}


def play(out, phase, cache, env, binary, warm):
    settings = out / ("settings-" + phase)
    configuration(settings, "tensorrt")
    config = settings / "play.toml"
    text = config.read_text().replace("upscale = true", "upscale = false")
    text = text.replace('span_precision = "balanced"', 'span_precision = "balanced"\ntemporal_fix = "off"')
    text = text.replace("smooth_motion = false", 'smooth_motion = false\nspan_order = "after"\nmotion_720p = false\nmotion_precision = "balanced"')
    text += '\n[updates]\nmode = "never"\n'
    if FOLDED_TAIL_SETTING is not None:
        text += '\n[experimental]\ngmfss_folded_tail = ' + ("true" if FOLDED_TAIL_SETTING else "false") + '\n'
    config.write_text(text)
    assert not tomllib.loads(config.read_text())["grade"]["enabled"]
    log, stats, bench = (out / (phase + "." + ext) for ext in ("log", "tsv", "toml"))
    argv = [str(binary / "kirari"), "play", str(SOURCE), "--debug", "--mute", "--no-resume",
            "--present=wayland", "--window=1280x720", "--seconds=3", "--start=220.0",
            "--work-height=1080", "--no-upscale", "--no-span-native", "--no-span-reuse",
            "--no-span-tiles", "--no-scene-map", "--sdr", "--rife=2", "--motion=gmfss",
            "--gmfss-native", "--gmfss-feature-reuse",
            f"--rife-model={binary / 'models/rife/rife_v4.22_lite.onnx'}",
            f"--gmfss-dir={binary / 'models/rife'}", f"--data-dir={settings}", f"--stats={stats}",
            f"--bench-out={bench}"]
    if warm:
        argv.append("--trt-cache-only")
    before = cache_identity(cache)
    (out / f"{phase}.command.json").write_text(json.dumps(argv, indent=2) + "\n")
    with gpu_telemetry(out / f"{phase}.gpu.tsv", True):
        player_run(argv, log, 360, env)
    after = cache_identity(cache)
    result = tomllib.loads(bench.read_text())
    log_text = log.read_text(errors="replace")
    added = set(after) - set(before)
    findings = {
        "gmfss_selected": "GMFSS union : à chaque instant en 1920x1080" in log_text,
        "split": "sans fusion entière" in log_text,
        "guard": "garde autonome admise" in log_text,
        "no_fallback": "RIFE à la place" not in log_text and "GMFSS séparé refusé" not in log_text,
        "grade_off": "profil GPU · grade HDR" not in log_text and not tomllib.loads(config.read_text())["grade"]["enabled"],
        "no_import": "plan préconstruit" not in log_text,
        "pair_contract": all(k in after and k not in before for k in PAIRS) if FULL_COLD and not warm else all(after.get(k) == before.get(k) for k in PAIRS),
        "expected_plan_count": len(after) == 3,
        "cold_or_warm": (before == after and "constructeur désactivé" in log_text and "construction de aji-v3-" not in log_text) if warm else (len(added) == (3 if FULL_COLD else 1) and "construction de aji-v3-" in log_text and (not before if FULL_COLD else all(after.get(k) == before.get(k) for k in PAIRS))),
    }
    if REQUIRE_COMBO14:
        findings.update({
            "combo14": "GridNet CUDA combo14, sans fusion entière" in log_text and
                       "GridNet combo14" in log_text and "combo14 non admis" not in log_text,
            "guard_real_load": "garde de chargement combo14 admise" in log_text,
        })
    if REQUIRE_LADDER:
        choices = [name for name in ("combo14", "mixte", "fixe FP32")
                   if f"GridNet CUDA {name}, sans fusion entière" in log_text]
        recipe = choices[0] if len(choices) == 1 else None
        findings.update({
            "ladder_choice": recipe is not None,
            "guard_real_load": recipe is not None and
                               f"garde de chargement {recipe} admise" in log_text,
        })
        result["gmfss_grid_recipe"] = recipe
    result.update({"findings": findings, "cache_before": before, "cache_after": after})
    (out / f"{phase}.result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(phase, findings, "new_frames", result.get("new_frames"), flush=True)
    assert all(findings.values()) and result["engine"].lower() == "tensorrt" and result["work_height"] == 1080
    return after


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-authorized", action="store_true", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    assert out.is_relative_to(UP) and not out.exists() and SOURCE.is_file()
    out.mkdir()
    env = player_environment(out)
    env["LD_LIBRARY_PATH"] = str(RUNTIME)
    env.pop("LD_PRELOAD", None)
    cache = Path(env["XDG_CACHE_HOME"]) / "kirari/engines"
    cache.mkdir(parents=True)
    seed_pairs(cache)
    cold = stage(out, "cold", True)
    warm = stage(out, "warm", False)
    with essai_exclusif(), (UP.parent / "rtx.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("kirari", "trtexec", "nvcc"):
            assert subprocess.run(["pgrep", "-x", name], stdout=subprocess.DEVNULL).returncode == 1
        play(out, "cold", cache, env, cold, False)
        play(out, "warm", cache, env, warm, True)


if __name__ == "__main__":
    main()
