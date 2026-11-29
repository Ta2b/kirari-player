"""Banc tête seule TemporalFix, CUDA original / TRT / Triton. Pas de promotion lecteur."""

import argparse
import ctypes as ct
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

from head_oracle import CENTER, check_shared, load_model, ort_fp32, pad_input, prepare

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qualifier import digest, essai_exclusif

SHAPE = (6, 25, 270, 480)
TILES = ((8, 4, 128, 64, 32, 4), (16, 4, 256, 128, 64, 8))
P = ct.c_void_p
I = ct.c_int


def capture(path, model_sha):
    data = path.parent / "manifest.json"
    manifest = json.loads(data.read_text())
    piece = next(x for x in manifest["pieces"].values() if x["role"] == "conf")
    files = [x for win in manifest["windows"] for x in win["inputs"] if x["role"] == "conf"]
    entry = next(x for x in files if x["input"] == path.name)
    if piece["piece_sha256"] != model_sha or tuple(entry["shape"]) != SHAPE or digest(path) != entry["input_sha256"]:
        raise ValueError("capture, forme ou poids non attestés")
    x = np.memmap(path, "<f2", "r", shape=SHAPE)
    if not np.isfinite(x).all() or not check_shared(x):
        raise ValueError("entrée non finie ou invariant centre non respecté")
    return x


def metric(y, ref):
    if y.shape != ref.shape or not np.isfinite(ref).all():
        raise ValueError("forme/oracle non valide")
    invalid = int(np.count_nonzero(~np.isfinite(y)))
    if invalid:
        return {"admis": False, "non_finis": invalid}
    y = y.astype(np.float32)
    d = np.abs(y - ref)
    # Sigmoïde réellement appliquée par blend_kernel après addition du masque commun.
    sig = lambda z: 1. / (1. + np.exp(-np.clip(z, -80., 80.)))
    prob = np.abs(sig(y) - sig(ref))
    rows = []
    for k in range(6):
        p = float(max(1., np.abs(ref[k]).max()))
        e, s = d[k], prob[k]
        rms = lambda x: float(np.sqrt(np.mean(x * x, dtype=np.float64)))
        row = {"peak": p, "max": float(e.max()), "p99": float(np.quantile(e, .99)), "rms": rms(e),
               "prob_max": float(s.max()), "prob_p99": float(np.quantile(s, .99)), "prob_rms": rms(s),
               "bord_max": float(max(e[..., 0, :].max(), e[..., -1, :].max(), e[..., :, 0].max(), e[..., :, -1].max()))}
        row["psnr"] = 20 * float(np.log10(p / row["rms"])) if row["rms"] else None
        row["admis"] = (row["max"] <= p / 128 and row["p99"] <= p / 256 and row["rms"] <= p / 512
                        and row["prob_max"] <= .003 and row["prob_p99"] <= .001 and row["prob_rms"] <= .0005)
        rows.append(row)
    return {"admis": all(r["admis"] for r in rows), "non_finis": 0, "appuis": rows}


class Native:
    def __init__(self, path, weights, bias, alpha):
        self.lib = ct.CDLL(str(path.resolve()))
        self.lib.head_create.argtypes = [P] * 6 + [ct.c_float, I]
        self.lib.head_create.restype = P
        self.lib.head_run.argtypes = [P, P, P, I, I, P]
        self.lib.head_destroy.argtypes = [P]
        values = [np.ascontiguousarray(x, dtype=np.float32) for x in (*weights, *bias)]
        self.handles = {}
        for mode, name in enumerate(("cuda-f16", "cuda-mixed", "cuda-f32")):
            handle = self.lib.head_create(*(v.ctypes.data for v in values), alpha, mode)
            if not handle:
                raise RuntimeError("tête native refusée : " + name)
            self.handles[name] = handle

    def launch(self, mode, src, dst, h, w, stream):
        code = self.lib.head_run(self.handles[mode], src.data_ptr(), dst.data_ptr(), h, w, stream.cuda_stream)
        if code != 0:
            raise RuntimeError(f"CUDA {mode}: {code}")

    def close(self):
        for h in self.handles.values():
            self.lib.head_destroy(h)


class Trt:
    def __init__(self, lib, plan, inspection):
        self.lib = ct.CDLL(str(lib.resolve()))
        self.lib.trt_head_create.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(I), ct.POINTER(I)]
        self.lib.trt_head_create.restype = P
        self.lib.trt_head_bind.argtypes = [P, P, P]
        self.lib.trt_head_run.argtypes = [P, P]
        self.lib.trt_head_destroy.argtypes = [P]
        ip, op = I(), I()
        self.handle = self.lib.trt_head_create(os.fsencode(plan), os.fsencode(inspection), ct.byref(ip), ct.byref(op))
        if not self.handle:
            raise RuntimeError("plan refusé, vérifier runtime/format")
        self.ip, self.op = ip.value, op.value

    def bind(self, src, dst):
        if self.lib.trt_head_bind(self.handle, src.data_ptr(), dst.data_ptr()):
            raise RuntimeError("liaison TensorRT refusée")

    def launch(self, stream):
        if self.lib.trt_head_run(self.handle, stream.cuda_stream):
            raise RuntimeError("enqueue TensorRT refusé")

    def close(self):
        self.lib.trt_head_destroy(self.handle)


def jit_evidence(exe, folder, tag):
    folder.mkdir(exist_ok=True, parents=True)
    ptx = folder / f"{tag}.ptx"
    cubin = folder / f"{tag}.cubin"
    ptx.write_text(exe.asm["ptx"])
    cubin.write_bytes(exe.asm["cubin"])
    command = ["/opt/cuda/bin/cuobjdump"]
    resources = subprocess.run([*command, "--dump-resource-usage", str(cubin)], capture_output=True, text=True, check=True).stdout
    (folder / f"{tag}.resources").write_text(resources)
    sass = subprocess.run([*command, "--dump-sass", str(cubin)], capture_output=True, text=True, check=True).stdout
    mma = Counter(re.findall(r"\b(HMMA\.[\w.]+)\b", sass))
    if not mma:
        raise RuntimeError("aucun HMMA dans compilation du noyau")
    stack = re.findall(r"\bSTACK:(\d+)", resources)
    local = re.findall(r"\bLOCAL:(\d+)", resources)
    if not stack or not local:
        raise RuntimeError("ressources stack/local non attestées")
    return {"regs": exe.n_regs, "spills": exe.n_spills, "shared": exe.metadata.shared, "mma": mma,
            "stack": max(map(int, stack)), "local": max(map(int, local)),
            "cubin_sha": digest(cubin), "resources": resources}


def telemetry(torch):
    process = subprocess.run(["nvidia-smi", "--query-gpu=timestamp,name,driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    return {"gpu": process.stdout.strip(), "allocated": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved()}


def measure(torch, graph, stream, events=24, batch=6):
    with torch.cuda.stream(stream):
        for _ in range(6):
            graph.replay()
        stream.synchronize()
        before = telemetry(torch)
        pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(events)]
        for start, end in pairs:
            start.record(stream)
            graph.replay()
            end.record(stream)
        stream.synchronize()
    values = [start.elapsed_time(end) * 1000. / batch for start, end in pairs]
    return {"samples_us": values, "p50": float(np.median(values)), "p95": float(np.quantile(values, .95)),
            "p99": float(np.quantile(values, .99)), "before": before, "after": telemetry(torch)}


def decide(records, baseline, candidate):
    cycles = []
    for cycle in range(2):
        samples = [x for x in records if x["baseline"] == baseline and x["candidate"] == candidate and x["cycle"] == cycle]
        a, b = ([x for x in samples if x["mode"] == mode] for mode in (baseline, candidate))
        if len(a) != 2 or len(b) != 2:
            raise ValueError("cycle ABBA incomplet")
        med = lambda seq, key: float(np.median([x[key] for x in seq]))
        gain = 1 - med(b, "p50") / med(a, "p50")
        cycles.append({"gain": gain, "a_p50": med(a, "p50"), "b_p50": med(b, "p50"),
                       "admis": gain >= .05 and all(med(b, q) <= med(a, q) for q in ("p95", "p99"))})
    return {"cycles": cycles, "admis": all(c["admis"] for c in cycles)}


def case(args, torch, triton, model, params, native, trt, x, label, report, timing, allowed):
    from head import fused_head

    h, w = x.shape[-2:]
    ref = ort_fp32(model, x)
    stream = torch.cuda.Stream()
    src = torch.from_numpy(pad_input(x)).to("cuda")
    weights = [torch.from_numpy(a).to("cuda") for a in params]
    y = torch.empty((6, h, w, 8), dtype=torch.float16, device="cuda")
    # TRT n'intervient que pour la forme exacte ; pas de pack/unpack dans les chronos.
    use_trt = (h, w) == (270, 480)
    if use_trt:
        trt_src = src if trt.ip == 32 else torch.from_numpy(np.ascontiguousarray(x).copy()).to("cuda")
        trt_dst = torch.empty_like(y) if trt.op == 8 else torch.empty((6, 1, h, w), dtype=torch.float16, device="cuda")
        trt.bind(trt_src, trt_dst)
    launch = {name: (lambda name=name: native.launch(name, src, y, h, w, stream)) for name in native.handles}
    if use_trt:
        launch["trt"] = lambda: trt.launch(stream)
    for tile in TILES:
        tx, ty, m1, m2, mo, warps = tile
        for share in (False, True):
            name = f"triton-{tx}x{ty}-{'share' if share else 'full'}"
            def invoke(tile=tile, share=share):
                tx, ty, m1, m2, mo, warps = tile
                return fused_head[(triton.cdiv(w, tx), triton.cdiv(h, ty), 1 if share else 6)](
                    src, *weights, y, h, w, tx, ty, m1, m2, mo, share, .2, num_warps=warps, num_stages=1)
            launch[name] = invoke
    out = {"shape": [6, 25, h, w], "qualite": {}, "code": {}}
    report["cases"][label] = out
    with torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.default_stream())
        for name, invoke in launch.items():
            target = trt_dst if name == "trt" else y
            target.fill_(float("nan"))
            try:
                exe = invoke()
                stream.synchronize()
                z = target.cpu().numpy()
                hwc = name != "trt" or trt.op == 8
                if hwc and name != "trt" and not np.all(z[..., 1:] == 0):
                    raise RuntimeError("padding HWC8 non nul")
                logical = z[..., 0][:, None] if hwc else z
                out["qualite"][name] = metric(logical, ref)
                if name.startswith("triton"):
                    compiled = jit_evidence(exe, args.output / f"code-{h}x{w}", name)
                    out["code"][name] = compiled
                    out["qualite"][name]["admis"] &= not (compiled["spills"] or compiled["stack"] or compiled["local"])
            except Exception as e:
                if not name.startswith("triton"):
                    raise
                out["qualite"][name] = {"admis": False, "error": repr(e)}
            if not out["qualite"][name]["admis"]:
                allowed.discard(name)
            print(label, name, out["qualite"][name]["admis"], flush=True)
    if not timing:
        return
    if "trt" not in allowed or not any(n.startswith("cuda") for n in allowed):
        report["arret"] = "aucun double témoin admissible"
        return
    candidates = sorted(n for n in allowed if n.startswith("triton"))
    if not candidates:
        report["arret"] = "aucun Triton admissible"
        return
    graphs = {}
    with torch.cuda.stream(stream):
        for name in sorted(allowed):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(6):
                    launch[name]()
            graphs[name] = graph
    # Pré-sélection CUDA dans le même périmètre ; ABBA ensuite face au plus rapide et au TRT.
    native_screen = {n: measure(torch, graphs[n], stream) for n in sorted(graphs) if n.startswith("cuda")}
    best_native = min(native_screen, key=lambda n: native_screen[n]["p50"])
    out["cuda_screen"] = native_screen
    out["best_cuda"] = best_native
    records = out["abba"] = []
    for candidate in candidates:
        for baseline in (best_native, "trt"):
            for cycle in range(2):
                for name in (baseline, candidate, candidate, baseline):
                    result = measure(torch, graphs[name], stream)
                    records.append({"baseline": baseline, "candidate": candidate, "cycle": cycle, "mode": name, **result})
    out["decision"] = {n: {b: decide(records, b, n) for b in (best_native, "trt")} for n in candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("onnx", "first002", "first013", "native", "trt_lib", "plan", "output"):
        parser.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--temp", type=Path, default=Path("/dev/shm"))
    parser.add_argument("--parity-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model, weights, biases, alpha = load_model(args.onnx)
    model_sha = digest(args.onnx)
    inputs = [capture(p, model_sha) for p in (args.first002, args.first013)]
    rng = np.random.default_rng(29011)
    synthetic = (rng.standard_normal((6, 25, 19, 47)) * .2).astype(np.float16)
    synthetic[:, CENTER] = synthetic[0, CENTER]
    params = prepare(weights, biases)
    # Garder les grandes entrées existantes, jamais de nouvelle sortie full-frame sur disque.
    report = {"model_sha": model_sha, "plan_sha": digest(args.plan), "native_sha": digest(args.native),
              "trt_lib_sha": digest(args.trt_lib), "captures": {p.name: digest(p) for p in (args.first002, args.first013)}, "cases": {}}
    with essai_exclusif(), tempfile.TemporaryDirectory(dir=args.temp) as tmp:
        os.environ["TRITON_CACHE_DIR"] = str(Path(tmp) / "triton")
        os.environ["CUDA_CACHE_PATH"] = str(Path(tmp) / "cuda")
        import torch
        import triton
        import onnxruntime as ort
        report.update({"torch": torch.__version__, "triton": triton.__version__, "ort": ort.__version__,
                       "device": torch.cuda.get_device_name(), "sm": torch.cuda.get_device_capability(),
                       "code_sha": {p.name: digest(p) for p in Path(__file__).parent.iterdir()
                                    if p.suffix in (".py", ".cpp", ".cu")}})
        native = Native(args.native, weights, biases, alpha)
        trt = Trt(args.trt_lib, args.plan, args.output / "engine-inspector.json")
        report["trt_pitch"] = [trt.ip, trt.op]
        allowed = set(native.handles) | {"trt"} | {f"triton-{t[0]}x{t[1]}-{m}" for t in TILES for m in ("share", "full")}
        try:
            for x, label in ((synthetic, "synthetic-19x47"), (inputs[1][..., 13:32, 21:68], "crop-real-19x47"),
                             (inputs[0], "first002"), (inputs[1], "first013")):
                case(args, torch, triton, model, params, native, trt, x, label, report,
                     label == "first013" and not args.parity_only, allowed)
                (args.output / "rapport.json").write_text(json.dumps(report, indent=2))
        finally:
            torch.cuda.synchronize()
            trt.close()
            native.close()
            (args.output / "rapport.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
