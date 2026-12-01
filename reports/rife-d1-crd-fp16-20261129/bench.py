"""D1 exact FP16 : diagnostic des 28 canaux, oracle CPU et CUDA Graph ABBA."""
import argparse
import ctypes as c
import fcntl
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/bench/span_native"))
sys.path.insert(0, str(ROOT / "tools/bench/zml"))
import rife_interblock as ri
from serie import essai_exclusif

ROLES = {"rgb_a": (0, 3), "rgb_b": (3, 6), "enc_a": (6, 10), "enc_b": (10, 14),
         "time": (14, 15), "mask": (15, 16), "attributes": (16, 24), "flow": (24, 28)}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(item):
    path = Path(item["path"])
    if digest(path) != item["sha256"]:
        raise RuntimeError(f"Fixture différente : {path}")
    x = np.fromfile(path, dtype="<f2").reshape(item["shape"])
    if not np.isfinite(x).all():
        raise RuntimeError(f"Fixture non finie : {path}")
    return x


def sessions(model):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])


def cpu_piece(session, x):
    return session.run(None, {session.get_inputs()[0].name: x.astype(np.float32)})[0].astype(np.float16)


def lite_inputs(model, cache, rgb, time):
    """Indépendant GPU, mêmes sources réelles, pièces FP32 + frontière FP16 explicite."""
    sha = digest(model)
    h, w = rgb[0].shape[-2:]
    prefix = f"rife_v4.22_lite-fusion3-{h}x{w}-{sha[:16]}-"
    original = {x.name: x.raw_data for x in onnx.load(model).graph.initializer}
    def load_piece(name):
        m = onnx.load(cache / f"{prefix}{name}.onnx")
        if any(x.name not in original or original[x.name] != x.raw_data for x in m.graph.initializer):
            raise RuntimeError(f"Poids non originaux : {name}")
        return sessions(ri.promote(m))
    encoder = load_piece("encode")
    enc = [cpu_piece(encoder, x) for x in rgb]
    heads = []
    ri.SCALE = (8, 4, 2, 1)
    for k in range(3):
        x = ri.cpu_glue(rgb, enc, time, heads, k)
        heads.append(cpu_piece(load_piece(f"bloc{k}"), x))
    return enc, heads, ri.cpu_glue(rgb, enc, time, heads, 3)


def fixture(args, time):
    data = json.loads((args.fixture / "manifest.json").read_text())
    common = data["common"]
    rgb = [read(common[key]) for key in ("rgb_a", "rgb_b")]
    if args.lite_pieces:
        scales = (8, 4, 2)
        enc, heads, oracle = lite_inputs(args.model, args.lite_pieces, rgb, time)
    else:
        if data["original_sha"] != digest(args.model):
            raise RuntimeError("Modèle incohérent avec les activations archivées")
        scales = (8, 8, 4, 2)
        entry = data["times"][str(time)]
        enc = [read(common[key]) for key in ("enc_a", "enc_b")]
        heads = [read(entry["inputs"][f"prev_y{k}"]) for k in range(3)] + [read(entry["oracle"]["y_first"])]
        oracle = read(entry["oracle"]["x_next"])
    if args.crop:
        # Une petite tuile réelle recadrée doit recalculer les bords du warp.
        h, w = 144, 208
        rgb = [np.ascontiguousarray(x[:, :, :h, :w]) for x in rgb]
        enc = [np.ascontiguousarray(x[:, :, :h, :w]) for x in enc]
        heads = [np.ascontiguousarray(x[:, :, :h // (2*d), :w // (2*d)]) for x, d in zip(heads, scales)]
        ri.SCALE = (*scales, 1)
        oracle = ri.cpu_glue(rgb, enc, time, heads, len(heads))
    h, w = rgb[0].shape[-2:]
    frame = np.concatenate([rgb[0][0], rgb[1][0], np.full((1, h, w), time, dtype=np.float16)])
    feats = [np.ascontiguousarray(x[0].transpose(1, 2, 0) if args.layout == "hwc4" else x[0]) for x in enc]
    ys = [np.ascontiguousarray(np.pad(x[0].transpose(1, 2, 0), ((0, 0), (0, 0), (0, 4)))) for x in heads]
    if any(y.shape != (h // (2*d), w // (2*d), 56) for y, d in zip(ys, scales)):
        raise RuntimeError("Contrat physique HWC56 incohérent")
    return (frame, *feats, *ys), oracle, h, w, len(ys)


def weights(path, k):
    m = onnx.load(path)
    init = {x.name: numpy_helper.to_array(x) for x in m.graph.initializer}
    prefix = f"block{k}.conv0.0.0"
    w, b = init[prefix + ".weight"], init[prefix + ".bias"]
    if w.shape != (16, 28, 3, 3) or w.dtype != np.float16 or b.shape != (16,):
        raise RuntimeError("Poids D1 inattendus")
    conv, = [n for n in m.graph.node if prefix + ".weight" in n.input]
    activation, = [n for n in m.graph.node if conv.output[0] in n.input]
    attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
    if (conv.op_type != "Conv" or attrs["strides"] != [2, 2] or attrs["pads"] != [1, 1, 1, 1] or
            activation.op_type != "LeakyRelu"):
        raise RuntimeError("Contrat Conv+LeakyReLU inattendu")
    slope = next(a.f for a in activation.attribute if a.name == "alpha")
    if slope != np.float32(.2):
        raise RuntimeError("Pente LeakyReLU inattendue")
    # Original 28 canaux : les quatre pads zéro n'ont aucun produit non nul.
    nw = np.ascontiguousarray(np.pad(w, ((0, 0), (0, 4), (0, 0), (0, 0))).transpose(0, 2, 3, 1))
    return w, b, nw


def conv_oracle(x, w, b):
    """ORT CPU Conv FP32 ; round bias→FP16 et LeakyReLU→FP16 comme l'épilogue natif."""
    _, _, h, width = x.shape
    graph = helper.make_graph([
        helper.make_node("Conv", ["x", "w", "b"], ["y"], strides=[2, 2], pads=[1, 1, 1, 1]),
    ], "d1_oracle", [helper.make_tensor_value_info("x", T.FLOAT, list(x.shape))],
       [helper.make_tensor_value_info("y", T.FLOAT, [1, 16, h // 2, width // 2])],
       [numpy_helper.from_array(w.astype(np.float32), "w"), numpy_helper.from_array(b.astype(np.float32), "b")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)], ir_version=9)
    y = sessions(model).run(None, {"x": x.astype(np.float32)})[0].astype(np.float16).astype(np.float32)
    y = np.where(y < 0, y * np.float32(.2), y).astype(np.float16)
    return y[0].transpose(1, 2, 0)


def same(name, a, b):
    if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        raise RuntimeError(f"{name}: sortie non finie")
    count = int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item())
    if count:
        raise RuntimeError(f"{name}: {count} codes FP16 différents")
    return {"values": a.numel(), "different_codes": count}


def metric(actual, reference, *, glue=False):
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise RuntimeError("Oracle non fini")
    delta = actual.astype(np.float32) - reference.astype(np.float32)
    ad = np.abs(delta)
    rms = math.sqrt(float(np.mean(delta * delta, dtype=np.float64)))
    ans = {"max": float(ad.max()), "rms": rms, "p99": float(np.quantile(ad, .99)),
           "psnr_peak1": -20 * math.log10(rms) if rms else None,
           "different_codes": int(np.count_nonzero(actual.view(np.uint16) != reference.view(np.uint16)))}
    if glue:
        # CPU indépendant : l'arithmétique bilinéaire GPU peut contracter un FMA.
        # Deux ULP half (ou 2^-10 près de zéro) au plus, sans erreur structurelle.
        ulp = np.spacing(np.abs(reference)).astype(np.float32)
        if np.any(ad > np.maximum(2 * ulp, np.float32(2**-10))):
            raise RuntimeError(f"Oracle colle hors garde : {ans}")
    else:
        # Garde exploratoire indépendante du changement de données ; le FP16 natif
        # n'est pas un oracle FP32. La porte dure est égalité bit à bit au témoin.
        if ans["rms"] > .005 or ans["max"] > .0625:
            raise RuntimeError(f"Oracle Conv+LeakyRelu hors garde : {ans}")
    return ans


class Bridge:
    def __init__(self, path, inputs, h, w, k, layout, nw, b):
        dll = c.CDLL(str(path.resolve()))
        dll.rife_d1_packed_bytes.restype = c.c_size_t
        dll.rife_d1_pack.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t]
        dll.rife_d1_pack.restype = c.c_int
        dll.rife_d1_launch.argtypes = [c.c_int] * 5 + [c.c_void_p] * 4 + [c.c_void_p] * 7
        dll.rife_d1_launch.restype = c.c_int
        self.call = dll.rife_d1_launch
        self.dll = dll
        pk = np.empty(dll.rife_d1_packed_bytes(), dtype=np.uint8)
        if dll.rife_d1_pack(nw.ctypes.data, pk.ctypes.data, pk.nbytes):
            raise RuntimeError("Rangement des poids invalide")
        self.inp = [torch.from_numpy(x).cuda() for x in inputs]
        self.heads = (c.c_void_p * k)(*[x.data_ptr() for x in self.inp[3:]])
        self.pw = torch.from_numpy(pk).cuda()
        self.bias = torch.from_numpy(b.astype(np.float32)).cuda()
        self.slope = torch.full((16,), .2, device="cuda", dtype=torch.float32)
        self.layout, self.h, self.w, self.k = layout, h, w, k
        self.outputs = [(torch.full((h, w, 4), float("nan"), device="cuda", dtype=torch.float16),
                         torch.full((h//2, w//2, 16), float("nan"), device="cuda", dtype=torch.float16))
                        for _ in range(2)]

    def run(self, mode, diag=None):
        result = self.outputs[mode]
        err = self.call(mode, int(self.layout == "hwc4"), self.k, self.h, self.w,
                        *[x.data_ptr() for x in self.inp[:3]], c.cast(self.heads, c.c_void_p),
                        self.pw.data_ptr(), self.bias.data_ptr(), self.slope.data_ptr(),
                        result[0].data_ptr(), result[1].data_ptr(), diag.data_ptr() if diag is not None else None,
                        torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f"CUDA D1 mode={mode}: {err}")


def graph_measure(bridge, mode, events, replays):
    graph = torch.cuda.CUDAGraph()
    for _ in range(8):
        bridge.run(mode)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        bridge.run(mode)
    for _ in range(16):
        graph.replay()
    torch.cuda.synchronize()
    raw = []
    for _ in range(events):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        raw.append(start.elapsed_time(end) / replays * 1000)
    return raw


def timing(bridge, args):
    cycles = []
    passed = True
    for _ in range(2):
        before = telemetry()
        row = [{"mode": mode, "raw_us": graph_measure(bridge, mode, args.events, args.replays)}
               for mode in (0, 1, 1, 0)]
        after = telemetry()
        grouped = []
        for mode in (0, 1):
            v = [t for r in row if r["mode"] == mode for t in r["raw_us"]]
            grouped.append(dict(zip(("p50", "p95", "p99"), map(float, np.quantile(v, [.5, .95, .99])))))
        a, b = grouped
        success = (a["p50"] - b["p50"] >= 20 and b["p50"] <= .95 * a["p50"] and
                   b["p95"] <= a["p95"] and b["p99"] <= a["p99"])
        passed &= success
        cycles.append({"arms": row, "summaries_us": grouped, "passed": success, "gpu_before": before, "gpu_after": after})
    return {"cycles": cycles, "passed": passed}


def telemetry():
    fields = "name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used"
    return subprocess.check_output(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader"], text=True).strip()


def exercise(args, now):
    inputs, oracle, h, w, k = fixture(args, now)
    ww, bias, native = weights(args.model, k)
    bridge = Bridge(args.library, inputs, h, w, k, args.layout, native, bias)
    for mode in (0, 1):
        bridge.run(mode)
    torch.cuda.synchronize()
    a, b = bridge.outputs
    exact = {"flow": same("flow compact", a[0], b[0]), "layer": same("Conv+LeakyRelu", a[1], b[1])}
    # Conserver le flot produit avant de le faire réécrire par les diagnostics.
    flow = a[0].clone()
    da, db = [torch.full((h, w, 32), float("nan"), device="cuda", dtype=torch.float16) for _ in range(2)]
    bridge.run(0, da)
    bridge.run(1, db)
    torch.cuda.synchronize()
    exact["glue"] = same("X complet HWC32", da, db)
    exact["flow_diagnostic"] = same("flot compact et X", flow, da[:, :, 24:28].contiguous())
    if int(torch.count_nonzero(da[:, :, 28:32])):
        raise RuntimeError("Pads non nuls")
    raw = da[:, :, :28].cpu().numpy()
    expected = oracle[0].transpose(1, 2, 0)
    roles = {name: metric(raw[:, :, lo:hi], expected[:, :, lo:hi], glue=True) for name, (lo, hi) in ROLES.items()}
    # Isoler la convolution des éventuels petits écarts FMA de la colle : oracle Conv
    # reçoit exactement le X qui est effectivement consommé (prouvé bit-identique).
    conv_actual = a[1].cpu().numpy()
    conv_expected = conv_oracle(np.ascontiguousarray(raw.transpose(2, 0, 1)[None]), ww, bias)
    roles["conv"] = metric(conv_actual, conv_expected)
    del da, db, raw, expected, conv_expected, flow
    torch.cuda.synchronize()
    result = {"time": now, "size": [h, w], "layout": args.layout, "k": k, "exact": exact, "oracle": roles}
    if args.bench:
        if (h, w) != (1088, 1920):
            raise RuntimeError("Ne pas chronométrer le crop")
        result["timing"] = timing(bridge, args)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lite-pieces", type=Path)
    parser.add_argument("--time", type=float, action="append", default=[])
    parser.add_argument("--crop", action="store_true")
    parser.add_argument("--layout", choices=("hwc4", "chw"), default="hwc4")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--validated", type=Path, action="append", default=[])
    parser.add_argument("--events", type=int, default=24)
    parser.add_argument("--replays", type=int, default=8)
    args = parser.parse_args()
    if args.events < 20 or args.replays <= 0 or args.output.exists():
        parser.error("Nombre événements/rejeux invalide ou sortie existante")
    identities = {"model_sha256": digest(args.model), "library_sha256": digest(args.library),
                  "fixture_manifest_sha256": digest(args.fixture / "manifest.json")}
    if args.bench:
        cases = []
        for v in args.validated:
            verified = json.loads(v.read_text())
            if any(verified.get(key) != value for key, value in identities.items()):
                parser.error(f"Parité périmée : {v}")
            cases.extend(verified["cases"])
        cases = [case for case in cases if case.get("layout") == args.layout and
                 all(detail["different_codes"] == 0 for detail in case["exact"].values())]
        required = {(1088, 1920, t) for t in (args.time or [.25, .75])}
        if not required <= {(*case["size"], case["time"]) for case in cases} or not any(case["size"] == [144,208] for case in cases):
            parser.error("Chrono interdit sans parité préalable des deux vrais instants et du crop")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with essai_exclusif(), (ROOT / "build/chantier-nvidia/rtx.lock").open("rb") as physical:
        fcntl.flock(physical.fileno(), fcntl.LOCK_EX)
        if subprocess.run(["pgrep", "-x", "kirari"], capture_output=True, timeout=10).returncode != 1:
            raise RuntimeError("Kirari actif ou garde de lecture indisponible")
        cap = torch.cuda.get_device_capability()
        if cap != (8, 9) or torch.cuda.get_device_properties(0).multi_processor_count != 60:
            raise RuntimeError("GPU différent de l'Ada 60 SM de référence")
        report = {"torch": torch.__version__, "ort": ort.__version__, "device": torch.cuda.get_device_name(),
                  **identities, "gpu_before": telemetry(), "cases": []}
        for now in args.time or [.25, .75]:
            if subprocess.run(["pgrep", "-x", "kirari"], capture_output=True, timeout=10).returncode != 1:
                raise RuntimeError("Lecture active, arrêt du banc")
            row = exercise(args, now)
            report["cases"].append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "timing"}), flush=True)
            args.output.write_text(json.dumps(report, indent=2))
        if args.bench and not all(row["timing"]["passed"] for row in report["cases"]):
            raise SystemExit("Porte de performance non franchie")


if __name__ == "__main__":
    main()
