"""Sélection à pleine taille, qualification des candidats, puis séries alternées face au CUDA direct."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qualifier import differences, digest, essai_exclusif
from triton_bench import emit


CORE = [(128, 8, 3, True, False, 1), (128, 4, 2, True, False, 1)]


def experiments(focused=False):
    yield from CORE
    if focused:
        for packed in (1, 2):
            for bm, warps in ((64, 4), (128, 4), (128, 8), (256, 8)):
                for stages in (2, 3):
                    for cache in ("", ".cg"):
                        yield bm, warps, stages, packed, False, 1, cache
        return
    for bm, warps in ((64, 4), (128, 4), (128, 8), (256, 4), (256, 8)):
        for stages in (1, 2, 3, 4, 5):
            yield bm, warps, stages, True, False, 1
        yield bm, warps, 3, False, False, 1
    yield 64, 2, 2, True, True, 1
    yield 128, 4, 2, True, False, 3
    for bm, warps in ((32, 2), (64, 2), (64, 4)):
        for stages in (1, 2, 3):
            yield "halo", bm, warps, stages


def bench(args, temp):
    import torch
    import triton
    from direct import direct
    from halo import halo
    from triton_c64 import convolution

    native = C.CDLL(str(args.cuda.resolve()))
    native.poids.argtypes = [C.c_void_p, C.c_void_p]
    native.lancer.argtypes = [C.c_void_p] * 4 + [C.c_int] * 2 + [C.c_void_p]
    if args.compare_bands:
        native.lancer_image.argtypes = native.lancer.argtypes
    full = np.memmap(args.fixture / "activations.f16", "<f2", "r").reshape(540, 960, 64)
    raw = (args.fixture / "poids.bin").read_bytes()
    krsc = np.frombuffer(raw[:73728], "<f2").reshape(64, 9, 64).copy()
    cuda_weights = np.empty(native.poids(krsc.ctypes.data, None), dtype=np.uint8)
    native.poids(krsc.ctypes.data, cuda_weights.ctypes.data)
    stream = torch.cuda.Stream()
    report = {
        "gpu": torch.cuda.get_device_name(),
        "triton": triton.__version__,
        "activation": digest(args.fixture / "activations.f16"),
        "poids": digest(args.fixture / "poids.bin"),
        "cuda_module": digest(args.cuda),
        "sélection": {},
        "passes": [],
    }

    def upload(data):
        return torch.from_numpy(data.copy()).cuda()

    with torch.cuda.stream(stream):
        w0, wp, wr, wn = map(upload, (krsc, np.ascontiguousarray(krsc.transpose(1, 2, 0)),
                                      np.ascontiguousarray(krsc.transpose(1, 0, 2)), cuda_weights))
        bias = upload(np.frombuffer(raw[73728:], "<f4"))
        x = upload(np.asarray(full))
        y = torch.empty_like(x)

        def launch(config, width, height, inp, out):
            if config in ("cuda", "cuda-image"):
                run = native.lancer_image if config == "cuda-image" else native.lancer
                code = run(inp.data_ptr(), wn.data_ptr(), bias.data_ptr(), out.data_ptr(),
                           width, height, stream.cuda_stream)
                if code:
                    raise RuntimeError(f"CUDA direct a renvoyé {code}")
                return None
            if config == "triton":
                return convolution[(triton.cdiv(width * height, 64),)](
                    inp, w0, bias, out, width, height, 64, 3, num_warps=4, num_stages=3)
            if config[0] == "halo":
                _, bm, warps, stages = config
                if width % bm:
                    return launch("triton", width, height, inp, out)
                return halo[(width * height // bm,)](
                    inp, wp, bias, out, width, height, bm, stages, num_warps=warps, num_stages=stages)
            bm, warps, stages, packed, split, unroll, *cache = config
            return direct[(triton.cdiv(width * height, bm),)](
                inp, (w0, wp, wr)[packed], bias, out, width, height, bm, stages, packed,
                split and width % bm == 0, unroll, *cache, num_warps=warps, num_stages=stages)

        def graph(config):
            launch(config, 960, 540, x, y)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                for _ in range(8):
                    launch(config, 960, 540, x, y)
            return g

        def measure(g, count):
            for _ in range(6):
                g.replay()
            pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                     for _ in range(count)]
            for start, stop in pairs:
                start.record(stream)
                g.replay()
                stop.record(stream)
            stream.synchronize()
            runs = [start.elapsed_time(stop) * 125 for start, stop in pairs]
            return {"mediane_us": float(np.median(runs)), "p95_us": float(np.percentile(runs, 95)),
                    "echantillons_us": runs}

        if args.trace:
            configs = [("cuda-direct", "cuda"), ("triton-initial", "triton"),
                       ("triton-regle", CORE[1])]
            for _, config in configs:
                launch(config, 960, 540, x, y)
            stream.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            for label, config in configs:
                with torch.cuda.nvtx.range(label):
                    for _ in range(12):
                        launch(config, 960, 540, x, y)
                    stream.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return

        timings = []
        for config in (() if args.compare_bands else dict.fromkeys(experiments(args.focused))):
            try:
                row = measure(graph(config), 10)
            except (triton.OutOfResources, triton.CompilationError) as err:
                report["sélection"][str(config)] = {"refus": str(err)}
                continue
            report["sélection"][str(config)] = row
            timings.append((row["mediane_us"], config))
            print(config, round(row["mediane_us"], 2), flush=True)

        if args.compare_bands:
            finalists = [("cuda", "cuda"), ("cuda-image", "cuda-image"), ("triton-regle", CORE[1])]
        else:
            finalists = [("cuda", "cuda"), ("triton", "triton")]
            selected = list(dict.fromkeys(CORE + [c for _, c in sorted(timings, key=lambda e: e[0])[:4]]))
            finalists += [(f"c{i}", c) for i, c in enumerate(selected)]
        graphs = {}
        for label, config in finalists:
            for width, height in ((31, 17), (960, 540)):
                inp = upload(np.ascontiguousarray(full[:height, :width]))
                out = torch.full_like(inp, float("nan"))
                exe = launch(config, width, height, inp, out)
                path = temp / "sortie.f16"
                out.cpu().numpy().tofile(path)
                oracle = args.references / f"cuda-direct-{width}x{height}.f16"
                if digest(oracle) not in (args.references / "SHA256SUMS").read_text().split():
                    raise ValueError(f"Empreinte CUDA inconnue pour {oracle}")
                quality = differences(path, oracle, width, height)
                report.setdefault("qualite", {}).setdefault(label, {})[f"{width}x{height}"] = quality
                if any(r["codes_differents"] or r["non_finis"] for r in quality.values()):
                    print(label, "écart contre le CUDA direct", flush=True)
                    break
                if width == 960:
                    if exe is not None:
                        report.setdefault("code", {})[label] = emit(exe, args.out / "isa", label)
                    graphs[label] = graph(config)

        report["finalistes"] = dict(finalists)
        comparisons = [("cuda", label) for label in list(graphs)[1:]]
        if args.compare_bands and all(label in graphs for label, _ in finalists):
            comparisons.append(("cuda-image", "triton-regle"))
        for reference, label in comparisons:
            for mode in (reference, label, label, reference):
                row = measure(graphs[mode], 24)
                report["passes"].append({"comparatif": label, "reference": reference, "voie": mode, **row})
                print(label, mode, row["mediane_us"], row["p95_us"], flush=True)
        (args.out / "rapport.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "references", "cuda", "out", "temp"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--focused", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trace", action="store_true")
    mode.add_argument("--compare-bands", action="store_true",
                      help="compare CUDA par bandes, CUDA sans bandes et Triton réglé, sans recherche de tuiles")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with essai_exclusif(), tempfile.TemporaryDirectory(dir=args.temp) as folder:
        os.environ.setdefault("TRITON_CACHE_DIR", folder)
        bench(args, Path(folder))
