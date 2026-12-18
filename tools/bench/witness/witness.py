#!/usr/bin/env python3
"""Witness of an NVIDIA backend change: lossless exports of a clip, before / after, compared.

The same player binary, two modules (the backend before and the one after, swapped next to the binary): only the
backend changes, the rest of the chain is identical. Each interpolation (rife, drba, gmfss) is exported by both
modules; RIFE and DistilDRBA are judged to the bit (framemd5), GMFSS, non-deterministic (atomics), by PSNR against
its own noise (two runs of the module before).

  witness.py --player build/…/src/app/kirari --before before.so --after after.so \\
            --data <settings folder> --clip clip.mkv [--output folder] [--interp rife,drba,gmfss]

Each export must have run on the expected engine (--engine, cuda by default): otherwise, if the kernel verdict
sends the chain to Vulkan, both exports are Vulkan and "bit-identical" proves nothing. The run's log must name
that engine in the "export: " line (the chain's SPAN, " · cuda · ", or DistilDRBA "Direct CUDA") and not say
"kernel verdict: the chain moves to": the settings' chain therefore keeps SPAN, or direct DistilDRBA.

The settings folder is copied for each run (play.toml, settings.toml: the wanted chain). The native RIFE verdict is
kept by code identity (verdict/rife_native_verdict.h): a change that does not touch RIFE's code reuses it as is.
The runs are serialised on the GPU bench lock (--lock), like the other benches.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile


def engine_refusal(log_text, engine):
    """The reason why this log does not prove an export on the wanted engine, or None."""
    if "kernel verdict: the chain moves to" in log_text:
        return "the kernel verdict sent the chain to Vulkan"
    lines = [l for l in log_text.splitlines() if "export: " in l and "; " in l]
    if not lines:
        return "no \"export: \" line in the log"
    # "Direct CUDA" goes through i18n::tr: the log carries it in the interface language.
    named = [f" · {engine} · "] + ([" · Direct CUDA", " · CUDA direct"] if engine == "cuda" else [])
    if not any(n in l for l in lines for n in named):
        return f"the exported chain does not name the {engine} engine: {lines[0].split('; ')[-1]}"
    return None


def export(args, module, interp, out_dir, tag):
    data = os.path.join(out_dir, f"data-{tag}")
    shutil.rmtree(data, ignore_errors=True)
    shutil.copytree(args.data, data, ignore=shutil.ignore_patterns("kirari.log*", "resume.tsv*"))
    shutil.copy(module, args.installed_module)
    mkv = os.path.join(out_dir, f"{tag}.mkv")
    cmd = ["flock", args.lock, args.player, "--debug", f"--data-dir={data}", "--mute", "--start=0",
           f"--keys=1:export-lossless={mkv}", f"--motion={interp}", args.clip]
    with open(os.path.join(out_dir, f"{tag}.log"), "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    if not os.path.exists(mkv):
        sys.exit(f"{tag}: no export (see {tag}.log)")
    log_path = os.path.join(data, "kirari.log")
    if not os.path.exists(log_path):
        log_path = os.path.join(out_dir, f"{tag}.log")
    with open(log_path, encoding="utf-8", errors="replace") as f:
        refusal = engine_refusal(f.read(), args.engine)
    if refusal:
        sys.exit(f"{tag}: {refusal} (see {log_path})")
    return mkv


def framemd5(mkv):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", mkv, "-map", "0:v", "-f", "framemd5", "-"],
                         capture_output=True, text=True, check=True).stdout
    return [l.split(",")[-1].strip() for l in out.splitlines() if not l.startswith("#")]


def psnr(a, b):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", a, "-i", b, "-lavfi", "[0:v][1:v]psnr=stats_file=-",
                          "-f", "null", "-"], capture_output=True, text=True, check=True).stdout
    v = [float(m.group(1).replace("inf", "1e9")) for m in re.finditer(r"psnr_avg:(\S+)", out)]
    d = [x for x in v if x < 1e8]
    return len(v), len(d), (min(d) if d else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--player", required=True)
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--interp", default="rife,drba,gmfss")
    p.add_argument("--engine", default="cuda", help="the engine each export must name in the log")
    p.add_argument("--lock", default=os.path.expanduser("~/kirari-reports/gpu-bench.lock"))
    args = p.parse_args()
    player_dir = os.path.dirname(os.path.realpath(args.player))
    args.installed_module = os.path.realpath(os.path.join(player_dir, "kirari_backend_cuda.so"))
    out_dir = args.output or tempfile.mkdtemp(prefix="witness-")
    os.makedirs(out_dir, exist_ok=True)
    kept = os.path.join(out_dir, "installed-module.so")
    shutil.copy(args.installed_module, kept)
    ok = True
    try:
        for interp in args.interp.split(","):
            a = export(args, args.before, interp, out_dir, f"{interp}-before")
            b = export(args, args.after, interp, out_dir, f"{interp}-after")
            if interp == "gmfss":
                noise = export(args, args.before, interp, out_dir, f"{interp}-before-2")
                n, d0, m0 = psnr(a, noise)
                n, d, m = psnr(a, b)
                held = m is None or (m0 is not None and m >= m0 - 0.5)
                print(f"{interp}: {d}/{n} different frames, PSNR min {m} dB; own noise {d0} frames, "
                      f"min {m0} dB: {'at the noise level' if held else 'BEYOND THE NOISE'}")
                ok &= held
            else:
                fa, fb = framemd5(a), framemd5(b)
                diff = sum(x != y for x, y in zip(fa, fb)) + abs(len(fa) - len(fb))
                print(f"{interp}: {'bit-identical' if diff == 0 else f'{diff} different frames'} "
                      f"({len(fa)} frames)")
                ok &= diff == 0
            for f in (a, b) + ((noise,) if interp == "gmfss" else ()):
                os.remove(f)
    finally:
        shutil.copy(kept, args.installed_module)
    print("witness holds" if ok else "witness does NOT hold")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
