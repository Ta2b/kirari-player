"""Qualification dense SPAN : oracle CPU FP32, présélection puis ABBA CUDA/TRT.

À lancer sous le verrou GPU du chantier, avec l'environnement ONNX Runtime CPU.
Les plans, les données de parité et tous les temps sont conservés dans --out.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from justesse_cpu import ecart, reference


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def command(args, directory, name, timeout=900):
    args = [str(value) for value in args]
    (directory / f"{name}.command.json").write_text(json.dumps(args, indent=2))
    with (directory / f"{name}.log").open("w") as log:
        subprocess.run(args, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=timeout)


def input_frame(args):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-ss", str(args.at), "-i", str(args.video),
        "-frames:v", "1", "-vf", f"scale={args.width}:{args.height}:flags=lanczos",
        "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-",
    ], timeout=60)
    rgb = np.frombuffer(raw, dtype="<f4").reshape(3, args.height, args.width)[[2, 0, 1]]
    half = rgb.astype("<f2")
    half.tofile(args.out / "input.f16")
    half.astype("<f4").tofile(args.out / "input.f32")
    return half.reshape(1, 3, args.height, args.width)


def native_command(args, candidate, output):
    return [args.native, args.model, args.height, args.width, args.out / "input.f32", output,
            "--fp16", *candidate["flags"]]


def trt_command(args, candidate):
    return [args.trtexec, f"--loadEngine={candidate['dir'] / 'model.plan'}",
            f"--shapes=input:1x3x{args.height}x{args.width}",
            f"--loadInputs=input:{args.out / 'input.f16'}"]


def build_trt(args, candidate):
    d = candidate["dir"]
    shape = f"input:1x3x{args.height}x{args.width}"
    command([args.trtexec, f"--onnx={args.model}", f"--saveEngine={d / 'model.plan'}",
             f"--minShapes={shape}", f"--optShapes={shape}", f"--maxShapes={shape}",
             f"--builderOptimizationLevel={candidate['level']}",
             f"--tilingOptimizationLevel={candidate['tiling']}", "--skipInference",
             "--profilingVerbosity=detailed", f"--exportLayerInfo={d / 'layers.json'}",
             f"--timingCacheFile={d / 'timing.cache'}"], d, "build")
    print(candidate["name"], "plan construit", flush=True)


def parity(args, candidate, oracle):
    d = candidate["dir"]
    if candidate["backend"] == "cuda":
        output = d / "parity.f32"
        command(native_command(args, candidate, output), d, "parity")
        dtype = "<f4"
    else:
        build_trt(args, candidate)
        command([*trt_command(args, candidate), "--warmUp=0", "--duration=0", "--iterations=1",
                 "--dumpRawBindingsToFile"], d, "parity")
        outputs = list(d.glob("output.*.fp16.raw"))
        if len(outputs) != 1:
            raise RuntimeError(f"sortie FP16 TensorRT unique attendue : {outputs}")
        output, dtype = outputs[0], "<f2"
    values = np.fromfile(output, dtype=dtype).reshape(oracle.shape)
    psnr, max_error, nonfinite = ecart(values, oracle)
    errors = np.abs(values.astype(np.float64) - oracle)
    finite = errors[np.isfinite(errors)]
    return {"psnr_db": float(psnr) if math.isfinite(psnr) else str(psnr),
            "max_abs": max_error, "p99_abs": float(np.quantile(finite, .99)) if finite.size else None,
            "nonfinite": nonfinite, "eligible": bool(psnr >= args.min_psnr and nonfinite == 0),
            "output_sha256": digest(output)}


def timing(args, candidate, label, iterations):
    d = candidate["dir"]
    if candidate["backend"] == "cuda":
        samples = d / f"{label}.ms.txt"
        command([*native_command(args, candidate, d / "scratch.f32"), "--bench", iterations,
                 "--bench-times", samples], d, label)
        values = np.loadtxt(samples, ndmin=1)
    else:
        samples = d / f"{label}.times.json"
        command([*trt_command(args, candidate), "--useCudaGraph", "--noDataTransfers", "--warmUp=1000",
                 "--duration=0", f"--iterations={iterations}", "--percentile=50,95,99",
                 f"--exportTimes={samples}"], d, label)
        values = np.asarray([row["computeMs"] for row in json.loads(samples.read_text())])
    if len(values) < iterations or not np.all(np.isfinite(values) & (values > 0)):
        raise RuntimeError(f"temps GPU incomplets : {candidate['name']} {label}")
    p50, p95, p99 = np.quantile(values, [.5, .95, .99])
    return {"candidate": candidate["name"], "pass": label, "count": int(len(values)),
            "p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99)}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def campaign(args):
    input_data = input_frame(args)
    write_json(args.out / "sha256.json", {str(path): digest(path) for path in
               (args.native, args.trtexec, args.model, args.video, args.out / "input.f16")})
    print("Oracle CPU FP32", flush=True)
    oracle = reference(args.model, input_data)
    if oracle.shape != (1, 3, 2 * args.height, 2 * args.width) or not np.isfinite(oracle).all():
        raise RuntimeError("oracle invalide")
    candidates = [{"name": name, "backend": "cuda", "flags": [flag]} for name, flag in
                  (("cuda-direct", "--no-winograd"), ("cuda-vertical", "--winograd-vertical"),
                   ("cuda-2d", "--winograd"))]
    candidates.extend({"name": f"trt-{level}-{tiling}", "backend": "trt", "level": level,
                       "tiling": tiling} for level, tiling in ((3, 0), (5, 3)))
    parities, prescreen = {}, []
    for c in candidates:
        c["dir"] = args.out / c["name"]
        c["dir"].mkdir()
        try:
            parities[c["name"]] = parity(args, c, oracle)
        except (subprocess.SubprocessError, OSError, ValueError, RuntimeError) as exc:
            parities[c["name"]] = {"eligible": False, "error": str(exc)}
        write_json(args.out / "parity.json", parities)
        print(c["name"], parities[c["name"]], flush=True)
    del oracle
    for c in candidates:
        if parities[c["name"]]["eligible"]:
            result = timing(args, c, "prescreen", args.prescreen)
            prescreen.append(result)
            print(result, flush=True)
    write_json(args.out / "prescreen.json", prescreen)
    selected = {}
    for backend in ("cuda", "trt"):
        valid = [r for r in prescreen if r["candidate"].startswith(backend)]
        if not valid:
            raise RuntimeError(f"aucun candidat {backend} admissible")
        name = min(valid, key=lambda r: (r["p50_ms"], r["p95_ms"]))["candidate"]
        selected[backend] = next(c for c in candidates if c["name"] == name)
    write_json(args.out / "selected.json", {key: value["name"] for key, value in selected.items()})
    abba = []
    for i, backend in enumerate(["cuda", "trt", "trt", "cuda"] * 2, 1):
        result = timing(args, selected[backend], f"abba-{i:02d}", args.iterations)
        abba.append(result)
        write_json(args.out / "abba.json", abba)
        print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "trtexec", "model", "video", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--at", type=float, default=3)
    parser.add_argument("--min-psnr", type=float, default=55)
    parser.add_argument("--prescreen", type=int, default=150)
    parser.add_argument("--iterations", type=int, default=300)
    args = parser.parse_args()
    if min(args.height, args.width, args.prescreen, args.iterations) <= 0 or args.height % 2 or args.width % 2:
        parser.error("dimensions positives paires et nombres de mesures positifs attendus")
    for name in ("native", "trtexec", "model", "video", "out"):
        setattr(args, name, getattr(args, name).resolve())
    args.out.mkdir(parents=True, exist_ok=False)
    command(["nvidia-smi", "-q"], args.out, "gpu-before")
    with (args.out / "gpu.csv").open("w") as stream:
        sampler = subprocess.Popen([
            "nvidia-smi", "--query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,utilization.gpu",
            "--format=csv", "-lms", "250",
        ], stdout=stream, stderr=subprocess.STDOUT)
        try:
            campaign(args)
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
            command(["nvidia-smi", "-q"], args.out, "gpu-after")


if __name__ == "__main__":
    main()
