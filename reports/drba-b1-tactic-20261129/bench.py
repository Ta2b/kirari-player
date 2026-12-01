"""Bounded DistilDRBA B1 (1080p) Cask tactics: CPU prepare, isolated GPU run."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path("/home/ta2b/Documents/Ultimate-Anime-VideoPlayer")
HERE = Path(__file__).resolve().parent
PROFILE = ROOT / "build/chantier-nvidia/lot2-drba-reprise-20261128/profil/.cache/kirari"
MODEL = ROOT / "build/lecteur-zml/src/app/models/rife/distil_drba_v2_lite.onnx"
PIECE = PROFILE / "modeles/distil_drba_v2_lite-fusion2-1088x1920-40bda3486348dd1a-bloc1.onnx"
BASE = PROFILE / "engines/aji-v3-075dbfc663df22ecc33cf1d7df6006bc2ddfe9a35a4d5560ce2b0171d0f29732.engine"
TRT = Path("/home/ta2b/.local/share/kirari/backends/tensorrt/11.3.0.99/trtexec")
HIST = ROOT / "reports/drba-split-import-33560f4b-20261129/oracle-metrics.json"
VIDEO_MANIFEST = ROOT / "build/chantier-nvidia/release-stable-playback-drba-hdr-final-20261129/manifest.json"
VIDEO = Path(json.loads(VIDEO_MANIFEST.read_text())["argv"][2])
LOCKS = (Path("/home/ta2b/kirari-reports/gpu-bench.lock"), ROOT / "build/chantier-nvidia/rtx.lock")
LIMIT = 100 * 1024**2
X = (1, 109, 136, 240)
Y = (1, 52, 68, 120)
XN = "/block1/Concat_output_0"
YN = "/block1/lastconv/lastconv.0/ConvTranspose_output_0"
ROLES = ((0, 16), (16, 20), (20, 52))  # 4 flow, 1 mask, 8 attributes after CRD DepthToSpace
IDENTITIES = {
    MODEL: "40bda3486348dd1ad33f728eeb669f5178e73051bd64ea10c767e0ab8cd17a50",
    PIECE: "43173dbe57b5db1c7636c47854f2e604feb0870597c9186c6236845d1ca6b85a",
    BASE: "2d990e380ea12028f942b842c16dc6cd7580afee26f1900bfe589c4d25bc4c28",
    TRT: "da8bb323985238dd930c5f77216af93b835b01c8405a9a03713e02e7a25b19ca",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def budget():
    total = 0
    for p in HERE.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except FileNotFoundError:
            pass
    require(total < LIMIT, f"budget 100 MiB dépassé : {total}")
    return total


def verify_identities():
    for path, expected in IDENTITIES.items():
        require(sha(path) == expected, f"empreinte inattendue : {path}")


def import_bench():
    sys.path.insert(0, str(ROOT / "tools/bench/qualite"))
    sys.path.insert(0, str(ROOT / "tools/bench/span_native"))
    import numpy as np
    from qualify_trt_linear import inputs, metrics
    return np, inputs, metrics


def prepare(args):
    """Only CPU; run when the parent permits the ORT work."""
    verify_identities()
    out = HERE / "cases"
    out.mkdir(exist_ok=False)
    np, inputs, _ = import_bench()
    import onnx
    from onnx import TensorProto, helper
    import onnxruntime as ort
    import fp32
    from modeles import pad

    def session(model):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        opt.inter_op_num_threads = 1
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(model.SerializeToString(), opt, providers=["CPUExecutionProvider"])

    source = fp32.promote(onnx.load(MODEL))
    require([v.name for v in source.graph.input] == ["pair01", "pair12"], "entrées DRBA inconnues")
    require(any(XN in node.output for node in source.graph.node), "sortie B1 absente")
    del source.graph.output[:]
    source.graph.output.extend([helper.make_tensor_value_info(XN, TensorProto.FLOAT, X)])
    capture = session(source)
    oracle = session(fp32.promote(onnx.load(PIECE)))
    require(capture.get_providers() == oracle.get_providers() == ["CPUExecutionProvider"], "oracle non CPU")
    cases = []

    def case(label, value, metadata):
        half = np.ascontiguousarray(value, dtype="<f2")
        require(half.shape == X and np.isfinite(half).all(), f"{label}: entrée invalide")
        ref = oracle.run([YN], {XN: half.astype(np.float32)})[0]
        require(ref.shape == Y and np.isfinite(ref).all(), f"{label}: oracle invalide")
        x, y = out / f"{label}.input.f16", out / f"{label}.oracle.f32"
        half.tofile(x)
        np.ascontiguousarray(ref, dtype="<f4").tofile(y)
        cases.append({"name": label, "input": x.name, "input_sha": sha(x), "oracle": y.name,
                      "oracle_sha": sha(y), **metadata})
        print(label, cases[-1]["input_sha"], flush=True)
        budget()

    for i, value in enumerate(inputs(X)):
        case(f"synthetic{i}", value, {"kind": "activation synthétique reproductible"})

    # Video bytes remain in RAM; only the 6.8 MiB intermediate and 1.6 MiB oracle per case are saved.
    video_sha = sha(args.video)
    if args.video == VIDEO:
        require(video_sha == json.loads(VIDEO_MANIFEST.read_text())["source_sha256"], "source vidéo modifiée")
    still = None
    for idx, seek in enumerate((args.seek_a, args.seek_b)):
        ff = subprocess.run(["ffmpeg", "-nostdin", "-v", "info", "-threads", "1", "-copyts",
                             "-ss", str(seek), "-i", str(args.video), "-map", "0:v:0", "-an", "-sn",
                             "-vf", "format=rgb24,showinfo", "-fps_mode", "passthrough", "-frames:v", "3", "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, timeout=60, check=True)
        pts = re.findall(r"\bn:\s*\d+.*?pts_time:([-\d.]+)", ff.stderr.decode("utf-8", "replace"))
        require(len(pts) >= 3, f"trio réel {idx}: PTS incomplets")
        pts = pts[:3]
        require(float(pts[0]) < float(pts[1]) < float(pts[2]), "PTS non strictement croissants")
        require(len(ff.stdout) == 3 * 1080 * 1920 * 3, "trio réel 1920×1080 requis")
        rgb = np.frombuffer(ff.stdout, dtype=np.uint8).reshape(3, 1080, 1920, 3)
        frames = [pad(image.astype(np.float32).transpose(2, 0, 1) / 255.)[0] for image in rgb]
        require(all(x.shape == (3, 1088, 1920) for x in frames), "padding inattendu")
        if idx == 0:
            still = frames[0]
        for tau in (0.5, 1.25):
            p = [np.empty((1, 7, 1088, 1920), dtype="<f2") for _ in range(2)]
            for n in range(2):
                p[n][0, :3], p[n][0, 3:6], p[n][0, 6] = frames[n], frames[n+1], tau / 2
            v = capture.run([XN], {"pair01": p[0].astype(np.float32),
                                  "pair12": p[1].astype(np.float32)})[0]
            case(f"real{idx}-tau{tau}", v, {"kind": "trio réel RGB24, noir centré", "seek": seek,
                                            "pts": pts, "tau": tau, "video_sha": video_sha})
    p = np.empty((1, 7, 1088, 1920), dtype="<f2")
    p[0, :3], p[0, 3:6], p[0, 6] = still, still, 0.25
    case("held", capture.run([XN], {"pair01": p.astype(np.float32), "pair12": p.astype(np.float32)})[0],
         {"kind": "dessin tenu (trois copies de la première source)", "tau": .5})
    historical = [r for r in json.loads(HIST.read_text()) if r["piece"] == "bloc1"]
    for i, row in enumerate(historical):
        require(cases[i]["input_sha"] == row["input_sha256"], "mire historique non reproduite")
    save(out / "manifest.json", {"source": str(args.video), "source_sha": video_sha, "ort": ort.__version__,
                                 "model": str(MODEL), "piece": str(PIECE), "cases": cases})
    budget()


@contextmanager
def locks():
    fds = []
    try:
        for p in LOCKS:
            fd = p.open("r+")
            fds.append(fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_idle()
        yield
    finally:
        for fd in reversed(fds):
            fd.close()


def check_idle():
    for program in ("kirari", "trtexec", "nsys", "ncu"):
        rc = subprocess.run(["pgrep", "-x", program], stdout=subprocess.DEVNULL, timeout=10).returncode
        require(rc == 1, f"{program} actif ou pgrep indisponible (exit {rc})")


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_group(proc):
    # Only kill the specific process group created by this Popen, never a global program name.
    for sig, seconds in ((signal.SIGTERM, 3), (signal.SIGKILL, 10)):
        proc.poll()
        if not group_alive(proc.pid):
            return
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            proc.poll()
            if not group_alive(proc.pid):
                return
            time.sleep(.05)
    raise RuntimeError(f"groupe {proc.pid} encore vivant ; arrêt total")


def command(args, folder, label, timeout=60):
    folder.mkdir(parents=True, exist_ok=True)
    budget()
    check_idle()
    cmd = [str(x) for x in args]
    save(folder / f"{label}.command.json", cmd)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(TRT.parent) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["TMPDIR"] = str(folder)
    with (folder / f"{label}.log").open("xb") as log:
        proc = subprocess.Popen(cmd, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                try:
                    rc = proc.wait(timeout=min(.5, remaining))
                    break
                except subprocess.TimeoutExpired:
                    budget()
            require(not group_alive(proc.pid), f"descendants encore actifs : {label}")
            require(rc == 0, f"{label} : exit {rc}")
        finally:
            stop_group(proc)
    budget()


def bindings(report):
    data = json.loads(report.read_text())
    tensors = data["I/O Tensors"]
    require(len(tensors) == 2, "deux bindings requis")
    for mode, name, shape in (("Input", XN, X), ("Output", YN, Y)):
        row, = [x for x in tensors if x["IOMode"] == mode]
        prof, = row["ProfileInfo"]
        require(row["Name"] == name and row["DataType"] == "Half" and tuple(row["Dimensions"]) == shape,
                f"shape/type de {mode} refusé")
        require(prof["Format"] == "Row major linear FP16 format (kLINEAR)" and
                all(tuple(prof[k]) == shape for k in ("MinShape", "OptShape", "MaxShape")
                    if mode == "Input" or k in prof) and row["Location"] == "Device" and
                not row["IsShapeInferenceIO"],
                f"profil physique de {mode} non CHW statique")
    residual = [l["TacticName"] for l in data["Layers"] if "/block1/convblock/convblock." in l["Name"]
                and l["LayerType"] == "CaskConvolution"]
    require(len(residual) == 8, "8 résidus Cask fusionnés requis")
    return {"residual_tactics": residual, "layers": len(data["Layers"]),
            "reformats": sum(l["LayerType"] == "Reformat" for l in data["Layers"])}


def infer(np, plan, case, folder, inspector=False):
    source = HERE / "cases" / case["input"]
    command([TRT, f"--loadEngine={plan}", f"--loadInputs={XN}:{source}", "--warmUp=0", "--duration=0",
             "--iterations=1", "--dumpRawBindingsToFile"] +
            ([f"--exportLayerInfo={folder / 'layers.json'}"] if inspector else []), folder, "infer")
    actual_in, = folder.glob("*.input.*.raw")
    actual_out, = folder.glob("*.output.*.raw")
    require(actual_in.stat().st_size == int(np.prod(X)) * 2 and sha(actual_in) == case["input_sha"],
            "binding physique d'entrée différent")
    require(actual_out.stat().st_size == int(np.prod(Y)) * 2, "taille physique de sortie différente")
    actual_in.unlink()  # duplicate dump, canonical input remains archived and hash verified
    return np.fromfile(actual_out, dtype="<f2").reshape(Y), sha(actual_out)


def qualify(np, metrics, label, plan, cases, baselines, out):
    rows = []
    for i, c in enumerate(cases):
        got, digest = infer(np, plan, c, out / c["name"], inspector=i == 0)
        ref = np.fromfile(HERE / "cases" / c["oracle"], dtype="<f4").reshape(Y).astype(np.float64)
        m = metrics(got, ref, ROLES)
        require(m["nonfinite"] == 0 and m["min_psnr_db"] >= 50., f"{label}/{c['name']}: oracle refusé")
        row = {"case": c["name"], "digest": digest, **m}
        if baselines is not None:
            b = baselines[i]
            row["bit_identical"] = digest == b["digest"]
            for a, old in zip(m["psnr_per_role_db"], b["psnr_per_role_db"]):
                require(a >= old - .5, f"{label}/{c['name']}: perte PSNR >0,5 dB")
            for key in ("max_abs_per_role", "p99_abs_per_role"):
                for a, old in zip(m[key], b[key]):
                    require(a <= max(1.1 * old, old + 1e-6),
                            f"{label}/{c['name']}: dégradation {key} >10% (plancher 1e−6)")
        rows.append(row)
        save(out / "metrics.json", rows)
    return rows, bindings(out / cases[0]["name"] / "layers.json")


def timing(np, plan, case, folder, label):
    command(["nvidia-smi", "--query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used",
             "--format=csv,noheader,nounits"], folder, "gpu-before")
    path = folder / "times.json"
    command([TRT, f"--loadEngine={plan}", f"--loadInputs={XN}:{HERE/'cases'/case['input']}",
             "--useCudaGraph", "--noDataTransfers", "--warmUp=1000", "--duration=0", "--iterations=1000",
             f"--exportTimes={path}", "--percentile=50,95,99"], folder, "timing", 60)
    rows = json.loads(path.read_text())
    us = np.array([(r["endComputeMs"] - r["startComputeMs"]) * 1000 for r in rows])
    require(len(us) >= 1000 and np.all(np.isfinite(us)) and np.all(us >= 0), "chrono invalide")
    command(["nvidia-smi", "--query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used",
             "--format=csv,noheader,nounits"], folder, "gpu-after")
    return {"label": label, "n": len(us), "p50_us": float(np.quantile(us, .5)),
            "p95_us": float(np.quantile(us, .95)), "p99_us": float(np.quantile(us, .99))}


def run():
    verify_identities()
    np, _, metrics = import_bench()
    manifest = json.loads((HERE / "cases/manifest.json").read_text())
    cases = manifest["cases"]
    require(len(cases) == 7, "7 mires requises")
    for c in cases:
        require(sha(HERE / "cases" / c["input"]) == c["input_sha"] and
                sha(HERE / "cases" / c["oracle"]) == c["oracle_sha"], "mire changée après préparation")
    out = HERE / "gpu"
    out.mkdir(exist_ok=False)
    primary = cases[4]  # real1, tau=.5 (real0 tau=.5 equals held)
    with locks():
        command([TRT, "--helpBuildRoute"], out, "help-route")
        require("[TensorRT v110300]" in (out / "help-route.log").read_text().splitlines()[0],
                "runtime de qualification non 11.3")
        base, base_inspector = qualify(np, metrics, "sealed", BASE, cases, None, out / "sealed")
        historical = [r for r in json.loads(HIST.read_text()) if r["piece"] == "bloc1"]
        for i, row in enumerate(historical):
            require(base[i]["digest"] == row["output_sha256"], "témoin scellé historique différent")
        plans = {"sealed": BASE}
        signatures = {"sealed": base_inspector}
        for n in (20, 40):
            folder = out / f"route{n}"
            label = f"route{n}"
            route = f"-cask_fusion:num_tactics={n}"
            common = [TRT, f"--onnx={PIECE}", "--device=0", "--builderOptimizationLevel=5",
                      "--tilingOptimizationLevel=3", "--inputIOFormats=chw", "--outputIOFormats=chw",
                      "--profilingVerbosity=detailed", f"--tuneBuildRoutes={route}", "--tuningSearch=fast"]
            command(common + ["--dryRun"], folder, "dry-run", 30)
            require("Expanded to 1 build route configurations" in (folder / "dry-run.log").read_text(),
                    f"{label}: route non bornée")
            winner = folder / "candidate.engine"
            command(common + ["--tuningTimeOut=120", f"--tuningCacheFile={folder/'tuning.json'}", "--saveAllEngines",
                              f"--saveEngine={winner}", f"--loadInputs={XN}:{HERE/'cases'/primary['input']}",
                              "--warmUp=500", "--duration=0",
                              "--iterations=150", "--percentile=50,95,99"], folder, "tuner", 180)
            require("[TensorRT v110300]" in (folder / "tuner.log").read_text().splitlines()[0],
                    "runtime du tuner non 11.3")
            rows = [json.loads(line) for line in (folder / "tuning.json").read_text().splitlines() if line.strip()]
            routes = [row for row in rows if "iter" in row]
            require(len(routes) == 1 and not routes[0]["crash"] and route in routes[0]["build_route"],
                    f"{label}: route réelle non vérifiée")
            plan = folder / f"candidate.engine.iter{routes[0]['iter']}"
            require(plan.is_file(), f"{label}: plan de route non sauvegardé")
            if winner.is_file() and sha(winner) == sha(plan):
                winner.unlink()  # same bytes as retained, explicitly route-indexed plan
            qualified, signatures[label] = qualify(np, metrics, label, plan, cases, base, folder / "parity")
            plans[label] = plan
            save(folder / "plan.json", {"sha": sha(plan), "route": routes[0], "inspector": signatures[label],
                                        "all_bit_identical": all(q["bit_identical"] for q in qualified)})
        save(out / "inspector.json", signatures)
        if signatures["route40"]["residual_tactics"] in (
                signatures["sealed"]["residual_tactics"], signatures["route20"]["residual_tactics"]):
            save(out / "verdict.json", {"decision": "stop : tactiques résiduelles inchangées"})
            return
        measured = []
        for j, label in enumerate(("sealed", "route40", "route40", "sealed",
                                   "sealed", "route40", "route40", "sealed",
                                   "route20", "route40", "route40", "route20")):
            measured.append(timing(np, plans[label], primary, out / f"abba-{j+1:02d}-{label}", label))
            save(out / "abba.json", measured)
        a = np.array([r["p50_us"] for r in measured[:8] if r["label"] == "sealed"])
        b = np.array([r["p50_us"] for r in measured[:8] if r["label"] == "route40"])
        p95a = np.array([r["p95_us"] for r in measured[:8] if r["label"] == "sealed"])
        p95b = np.array([r["p95_us"] for r in measured[:8] if r["label"] == "route40"])
        p99a = np.array([r["p99_us"] for r in measured[:8] if r["label"] == "sealed"])
        p99b = np.array([r["p99_us"] for r in measured[:8] if r["label"] == "route40"])
        control = np.array([r["p50_us"] for r in measured[8:] if r["label"] == "route20"])
        control_b = np.array([r["p50_us"] for r in measured[8:] if r["label"] == "route40"])
        gain = 1 - float(np.median(b) / np.median(a))
        gains = [1 - float(np.median(b[i:i+2]) / np.median(a[i:i+2])) for i in (0, 2)]
        control_gain = 1 - float(np.median(control_b) / np.median(control))
        pass_local = min(gains) >= .05 and np.median(p95b) <= np.median(p95a) and \
                     np.median(p99b) <= np.median(p99a) and control_gain >= .05
        save(out / "verdict.json", {"median_gain": gain, "abba_gains": gains, "control_gain": control_gain,
             "decision": "candidat local seulement : vérifier consommateur/chaîne" if pass_local else "stop",
             "promotion": False, "total_bytes": budget()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    modes.add_parser("preflight")
    prep = modes.add_parser("prepare")
    prep.add_argument("--video", type=Path, default=VIDEO)
    prep.add_argument("--seek-a", type=float, default=220.)
    prep.add_argument("--seek-b", type=float, default=245.)
    modes.add_parser("run")
    args = p.parse_args()
    if args.mode == "preflight":
        verify_identities()
        print(json.dumps({str(path): expected for path, expected in IDENTITIES.items()}, indent=2))
    elif args.mode == "prepare":
        prepare(args)
    else:
        run()
