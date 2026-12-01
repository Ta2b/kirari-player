#!/usr/bin/env python3
"""Diagnostic Nsight par nœud, TemporalFix Light dans une vraie chaîne RIFE 4.22.

Deux recettes isolées, même binaire, mêmes plans, grade désactivé. Une trace
n'est pas un chrono de qualification. Le cache de départ n'est jamais modifié.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/bench/zml"))
from lecture import player_environment, run  # noqa: E402
from serie import essai_exclusif  # noqa: E402


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def combined_module():
    location = ROOT / "build/chantier-nvidia/lecture-combinee.py"
    spec = importlib.util.spec_from_file_location("kirari_combined_profile", location)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def catalog(cache):
    paths = sorted(cache.rglob("*.engine"))
    if not paths:
        raise ValueError("cache sans plans TensorRT")
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("plans de profil non réguliers")
    return {str(path.relative_to(cache)): {"size": path.stat().st_size, "sha256": digest(path)}
            for path in paths}


def player_command(args, data, base, native):
    return [str(args.kirari), "play", str(args.video), "--debug", "--mute", "--no-resume",
            "--sdr", "--no-scene-map", "--no-rife-native", "--rife-hwc8", "--trt-cache-only",
            f"--window={args.window}", "--present=wayland", f"--start={args.start}",
            f"--seconds={args.seconds}", "--work-height=1080", "--rife=7", "--motion=rife",
            f"--model={args.models / 'onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx'}",
            f"--rife-model={args.models / 'rife/rife_v4.22_lite.onnx'}",
            f"--data-dir={data}", f"--stats={base}.tsv", f"--bench-out={base}.toml",
            *(["--tfix-native"] if native else [])]


def run_profile(args):
    combined = combined_module()
    source = args.cache_from / "profil/.cache/kirari"
    module = args.kirari.parent / "kirari_backend_tensorrt.so"
    models = [args.models / "onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
              args.models / "rife/rife_v4.22_lite.onnx",
              args.models / "temporalfix/temporalfix_s1_v1.1_op18_fp16.onnx"]
    for path in (args.kirari, module, args.video, *models):
        if not path.is_file():
            raise ValueError(f"fichier absent : {path}")
    before = catalog(source)
    # Cette source doit être le petit profil ABBA déjà attesté, pas le cache utilisateur complet.
    cache_bytes = sum(path.stat().st_size for path in source.rglob("*") if path.is_file())
    if cache_bytes > 220 * 1024**2:
        raise ValueError("profil trop volumineux : utiliser le profil minimal ABBA")
    manifest = {"player": str(args.kirari), "player_sha256": digest(args.kirari),
                "module_sha256": digest(module), "video": str(args.video), "video_sha256": digest(args.video),
                "models": {str(path): digest(path) for path in models}, "plans": before,
                "recipe": "SDR, grade off, 165 Hz, TFix Light demi, SPAN natif, RIFE422 blocs TRT HWC8",
                "seconds": args.seconds, "start": args.start, "scope": "trace diagnostique, pas chrono"}
    if args.validate_only:
        print(json.dumps({**manifest, "cache_bytes": cache_bytes}, ensure_ascii=False, indent=2))
        return
    if not args.out.is_relative_to(Path("/tmp")) or args.out == Path("/tmp"):
        raise ValueError("traces volumineuses dans un nouveau dossier sous /tmp uniquement")
    if shutil.disk_usage(args.out.parent).free < 700 * 1024**2 + cache_bytes:
        raise ValueError("réserve temporaire insuffisante")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    screen = subprocess.check_output(["kscreen-doctor", "-o"], text=True)
    (args.out / "screen-before.log").write_text(screen)
    if not re.search(r"3840x2160@165\.00\*", screen):
        raise RuntimeError("mode 4K165 réel non attesté ; ne pas modifier l'écran")
    shared_profile = args.out / "profil/.cache/kirari"
    shutil.copytree(source, shared_profile)
    if catalog(shared_profile) != before:
        raise RuntimeError("copie de plans non identique")
    env = player_environment(args.out)
    results = []
    with essai_exclusif():
        for native, tag in ((False, "A-tfix-trt"), (True, "B-tfix-native-trial")):
            data, base = args.out / f"reglages-{tag}", args.out / tag
            combined.configure(data, "cuda", False)
            command = ["nsys", "profile", "--trace=cuda,nvtx,osrt,vulkan", "--sample=none",
                       "--cpuctxsw=none", "--cuda-graph-trace=node", "--delay=3", f"--output={base}",
                       *player_command(args, data, base, native)]
            (args.out / f"{tag}.command.json").write_text(json.dumps(command, indent=2) + "\n")
            print(tag, flush=True)
            run(command, args.out / f"{tag}.log", args.timeout, env)
            result = combined.assess(base, "cuda", "rife422", "rife-trt-blocks")
            text = (args.out / f"{tag}.log").read_text(errors="replace")
            result["tfix_route_lines"] = [line for line in text.splitlines()
                if "TemporalFix natif" in line or "TemporalFix fusionné" in line or "stabilisation temporelle" in line]
            result["tag"] = tag
            results.append(result)
            (args.out / "resultats.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
            # Noms de noyaux et trafic agrégés ; garder aussi la trace brute pour attribution NVTX.
            cmd = ["nsys", "stats", "--report", "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum",
                   "--format", "csv", str(base) + ".nsys-rep"]
            with (args.out / f"{tag}.kernels.csv").open("w") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            if result["validation"]:
                raise RuntimeError(f"diagnostic invalide {tag}: {result['validation']} (trace conservée)")
            if catalog(shared_profile) != before:
                raise RuntimeError("plans de profil modifiés en cache-only")
    if catalog(source) != before:
        raise RuntimeError("profil source a changé")
    (args.out / "screen-after.log").write_text(subprocess.check_output(["kscreen-doctor", "-o"], text=True))
    print(f"Preuves : {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kirari", "models", "video", "cache-from", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--start", type=float, default=220.0)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--window", default="1280x720")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not 6 <= args.seconds <= 10 or args.timeout <= args.seconds or not math.isfinite(args.start) or args.start < 0:
        parser.error("trace 6–10 s et délai supérieur attendus")
    for name in ("kirari", "models", "video", "cache_from", "out"):
        setattr(args, name, getattr(args, name).resolve())
    run_profile(args)


if __name__ == "__main__":
    main()
