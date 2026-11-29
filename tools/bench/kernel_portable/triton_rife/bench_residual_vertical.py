"""Mesure huit ResConv RIFE D1 : CUDA résident, Triton direct, F2 vertical."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from residual_vertical_oracle import ort_states, transform_weights


CONFIG = {"triton-direct": (64, 4, False), "vertical-m32w4-3tap": (32, 4, False),
          "vertical-m32w4-packed": (32, 4, True), "vertical-m64w4-packed": (64, 4, True)}
MAX_ERROR, RMS_ERROR = .008, .0005  # Porte historique du banc C32 (pas un seuil vidéo).


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def metrics(x, ref):
    if x.shape != ref.shape or x.dtype != np.float16 or ref.dtype != np.float16:
        raise ValueError("États HWC FP16 comparables requis")
    if not np.isfinite(ref).all():
        raise ValueError("Oracle non fini")
    non_finite = int(np.count_nonzero(~np.isfinite(x)))
    if non_finite:
        return {"non_finite": non_finite, "admis": False}
    diff = np.abs(x.astype(np.float32) - ref.astype(np.float32))
    rms = float(np.sqrt(np.mean(diff * diff, dtype=np.float64)))
    maximum = float(diff.max())
    peak = float(np.max(np.abs(ref.astype(np.float32))))
    return {"non_finite": 0, "rms": rms, "max": maximum, "p99": float(np.quantile(diff, .99)),
            "psnr_db": (float(20 * np.log10(peak / rms)) if peak and rms else None),
            "peak": peak, "codes_differents": int(np.count_nonzero(x.view(np.uint16) != ref.view(np.uint16))),
            "admis": maximum <= MAX_ERROR and rms <= RMS_ERROR}


def fixture(path):
    h, w = map(int, (path / "shape.txt").read_text().split()[:2])
    if (h, w) != (272, 480):
        raise ValueError("Capture réelle D1 480×272 attendue")
    x = np.fromfile(path / "input.f16", dtype="<f2").reshape(h, w, 32)
    if not np.isfinite(x).all():
        raise ValueError("Activation non finie")
    return x


def snapshots(torch):
    cmd = ["nvidia-smi", "--query-gpu=timestamp,name,driver_version,temperature.gpu,power.draw,"
           "clocks.sm,clocks.mem,memory.used", "--format=csv,noheader,nounits"]
    info = subprocess.run(cmd, text=True, capture_output=True, check=False)
    return {"nvidia_smi": info.stdout.strip(), "nvidia_smi_rc": info.returncode,
            "torch_pic_alloue_octets": torch.cuda.max_memory_allocated(),
            "torch_pic_reserve_octets": torch.cuda.max_memory_reserved()}


def measure(torch, graph, count, batch):
    for _ in range(8):
        graph.replay()
    torch.cuda.synchronize()
    before = snapshots(torch)
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(count)]
    for start, end in events:
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    times = [start.elapsed_time(end) * 1000 / batch for start, end in events]
    return {"p50_us": float(np.median(times)), "p95_us": float(np.quantile(times, .95)),
            "p99_us": float(np.quantile(times, .99)), "samples_us": times,
            "avant": before, "apres": snapshots(torch)}


def decide(passes, candidate):
    decisions = []
    for cycle in range(2):
        pair = [p for p in passes if p["concurrent"] == candidate and p["cycle"] == cycle]
        if len(pair) != 4:
            raise ValueError("Série ABBA incomplète")
        a = [p for p in pair if p["variante"] == "cuda"]
        b = [p for p in pair if p["variante"] == candidate]
        if len(a) != 2 or len(b) != 2:
            raise ValueError("Témoin et candidat obligatoires")
        median = lambda group, field: float(np.median([p[field] for p in group]))
        base, other = median(a, "p50_us"), median(b, "p50_us")
        decisions.append({"cycle": cycle, "cuda_p50_us": base, "candidat_p50_us": other,
                          "gain": 1. - other / base,
                          "admis": other <= .85 * base and other <= 240.
                          and all(median(b, field) <= median(a, field) for field in ("p95_us", "p99_us"))})
    return {"cycles": decisions, "admis": all(d["admis"] for d in decisions)}


def compare(args, source, params, packed, native, label, modes, report, clock):
    import torch
    import triton
    from finish import FINISH_OPTIONS
    from residual import residual_c32
    from residual_vertical import residual_vertical

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from triton_bench import emit

    h, w, _ = source.shape
    x = torch.from_numpy(np.ascontiguousarray(source)).cuda()
    buffers = {m: [torch.empty_like(x), torch.empty_like(x)] for m in modes}
    current = dict.fromkeys(modes, x)
    compiled = {}
    checks = {m: [] for m in modes}

    def enqueue(mode, weight, src, dst):
        c_w, t_w, u, b, slope = weight
        if mode == "cuda":
            status = native(*(v.data_ptr() for v in (src, c_w, b, slope, dst)),
                            h, w, torch.cuda.current_stream().cuda_stream)
            if status:
                raise RuntimeError(f"Natif CUDA: {status}")
            return None
        bm, warps, combine = CONFIG[mode]
        if mode == "triton-direct":
            return residual_c32[(triton.cdiv(h*w, bm),)](
                src, t_w, b, slope, dst, h, w, bm, num_warps=warps, **FINISH_OPTIONS)
        return residual_vertical[(triton.cdiv(w, bm), triton.cdiv(h, 2))](
            src, u, b, slope, dst, h, w, bm, combine, num_warps=warps, **FINISH_OPTIONS)

    for i, independent in enumerate(ort_states(source, params)):
        results = {}
        for mode in modes:
            target = buffers[mode][i % 2]
            target.fill_(float("nan"))
            if i == 0:
                print(f"Compilation {label} {mode}", flush=True)
            module = enqueue(mode, packed[i], current[mode], target)
            current[mode] = target
            results[mode] = target.cpu().numpy()
            if module and mode not in compiled:
                compiled[mode] = emit(module, args.output / f"code-{h}x{w}", mode)
        for mode, out in results.items():
            checks[mode].append({"couche": i, "ort_fp32": metrics(out, independent),
                                 "cuda": metrics(out, results["cuda"])})

    admitted = {mode for mode in modes if all(
        result["ort_fp32"]["admis"] and result["cuda"]["admis"] for result in checks[mode])}
    entry = {"source": label, "forme": [h, w, 32], "qualite": checks, "admis": sorted(admitted),
             "compilation": compiled, "rejeu": []}
    report["cas"].append(entry)
    (args.output / "rapport.json").write_text(json.dumps(report, indent=2) + "\n")
    if not clock or args.quality_only or "cuda" not in admitted:
        return

    # Un graphe contient huit corps complets (64 noyaux) ; le temps publié est
    # par corps de huit résidus, sans copies, ORT, compilateur ni pression ajoutée.
    batch = 8
    graphs = {}
    admitted &= clock
    if "cuda" not in admitted:
        return
    if args.profile:
        if args.profile not in admitted:
            raise SystemExit("Candidat refusé par la parité : aucune capture Nsight")
        admitted = {args.profile}
        batch = 1
    for mode in modes:
        if mode not in admitted:
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(batch):
                src = x
                for i, weight in enumerate(packed):
                    dst = buffers[mode][i % 2]
                    enqueue(mode, weight, src, dst)
                    src = dst
        graphs[mode] = graph
    if args.profile:
        graph = graphs[args.profile]
        for _ in range(8):
            graph.replay()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        graph.replay()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        entry["profile"] = {"variante": args.profile, "corps_par_graphe": 1}
        (args.output / "rapport.json").write_text(json.dumps(report, indent=2) + "\n")
        return
    for candidate in modes:
        if candidate == "cuda" or candidate not in graphs:
            continue
        for cycle in range(2):
            for mode in ("cuda", candidate, candidate, "cuda"):
                sample = measure(torch, graphs[mode], args.samples, batch)
                entry["rejeu"].append({"concurrent": candidate, "cycle": cycle, "variante": mode, **sample})
                print(label, candidate, mode, sample["p50_us"], sample["p95_us"], flush=True)
                (args.output / "rapport.json").write_text(json.dumps(report, indent=2) + "\n")
    entry["decision_microbanc"] = {m: decide(entry["rejeu"], m) for m in graphs if m != "cuda"}
    (args.output / "rapport.json").write_text(json.dumps(report, indent=2) + "\n")
    return admitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, nargs="+", required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--native-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temp", type=Path, default=Path("/dev/shm"))
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--config", nargs="+", choices=list(CONFIG), default=list(CONFIG))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--quality-only", action="store_true")
    action.add_argument("--profile", choices=["cuda", *CONFIG])
    args = parser.parse_args()
    if args.samples < 20 or len(set(args.config)) != len(args.config):
        parser.error("Au moins 20 échantillons, variantes uniques")
    if args.profile and args.profile != "cuda" and args.profile not in args.config:
        parser.error("--profile doit désigner une variante de --config")
    if args.profile and len(args.fixture) != 1:
        parser.error("Une capture réelle à la fois sous Nsight")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "rapport.json").exists():
        parser.error("Rapport existant : choisir un nouveau dossier")

    import torch
    import triton
    import onnxruntime as ort
    from bench import essai_exclusif
    from bench_residual import layers, native_api

    modes = ("cuda", *args.config)
    params = layers(args.onnx)
    pack, launch, halo = native_api(args.native)
    if not halo:
        raise ValueError("Le meilleur CUDA résident (halo) est requis ; pas le CUDA stock")
    with essai_exclusif(), tempfile.TemporaryDirectory(dir=args.temp) as temp:
        os.environ["TRITON_CACHE_DIR"] = str(Path(temp) / "cache")
        os.environ["TRITON_DUMP_PTXAS_LOG"] = "1"
        packed = []
        for weight, bias, slope in params:
            dense = np.ascontiguousarray(weight.transpose(0, 2, 3, 1))
            cuda_weight = np.empty_like(dense)
            pack(dense.ctypes.data, cuda_weight.ctypes.data)
            direct = np.ascontiguousarray(weight.transpose(2, 3, 1, 0))
            u = np.ascontiguousarray(transform_weights(weight).transpose(1, 0, 2, 3))
            packed.append(tuple(torch.from_numpy(a).cuda() for a in (cuda_weight, direct, u, bias, slope)))
        report = {"gpu": torch.cuda.get_device_name(), "sm": torch.cuda.get_device_capability(),
                  "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
                  "ptxas": subprocess.check_output([triton.knobs.nvidia.ptxas.path, "--version"], text=True),
                  "ort": ort.__version__, "onnx_sha256": sha(args.onnx), "native_sha256": sha(args.native),
                  "native_commit": args.native_commit, "commit": subprocess.check_output(
                      ["git", "rev-parse", "HEAD"], text=True).strip(), "argv": sys.argv,
                  "source_sha256": {p.name: sha(p) for p in (Path(__file__),
                      Path(__file__).with_name("residual_vertical.py"),
                      Path(__file__).with_name("residual_vertical_oracle.py"))},
                  "seuils": {"activation_max": MAX_ERROR, "activation_rms": RMS_ERROR,
                             "gain_p50_min": .15, "historique_us_cible": 240.},
                  "cas": []}
        if report["sm"] != (8, 9):
            raise ValueError("Ce premier banc est réservé à Ada SM89")
        for path in args.fixture:
            src = fixture(path)
            label = f"{path}:{sha(path / 'input.f16')}"
            compare(args, src[:19, :47].copy(), params, packed, launch, label + ":crop", modes, report, set())
            crop_admission = set(report["cas"][-1]["admis"])
            compare(args, src, params, packed, launch, label, modes, report, crop_admission)
        eligible = set(modes)
        for case in report["cas"]:
            eligible &= set(case["admis"])
        report["admis_tous_cas"] = sorted(eligible)
        timed = [case["decision_microbanc"] for case in report["cas"] if "decision_microbanc" in case]
        report["microbanc_admis"] = sorted(m for m in eligible - {"cuda", "triton-direct"}
                                           if timed and all(t.get(m, {}).get("admis", False) for t in timed))
        (args.output / "rapport.json").write_text(json.dumps(report, indent=2) + "\n")
        if "cuda" not in eligible or not (eligible - {"cuda", "triton-direct"}):
            raise SystemExit("Porte de parité refusée : rapport conservé")


if __name__ == "__main__":
    main()
