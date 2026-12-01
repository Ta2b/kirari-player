"""Independent FP32 oracle for the six real plans produced by the raw NVIDIA builder."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/bench/span_native"))
from justesse_cpu import fp32, ecart
from prepare_rife_block_inputs import capture_model
from prepare_tfix_block_inputs import pool_rgb48, pack_window
from qualify_trt_linear import metrics


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decoded_window(video, first):
    select = f"select=between(n\\,{first}\\,{first + 6})"
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-threads", "2", "-filter_threads", "2", "-i", str(video),
        "-map", "0:v:0", "-vf", select + ",scale=640:360:in_color_matrix=bt709:in_range=tv:out_range=pc:flags=lanczos,format=rgb48le",
        "-fps_mode", "passthrough", "-frames:v", "7", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"],
        timeout=60)
    frames = np.frombuffer(raw, dtype="<u2").reshape(7, 360, 640, 3)
    span = np.ascontiguousarray((frames[3].transpose(2, 0, 1).astype(np.float32) / 65535.)[None], dtype="<f2")
    half = [pool_rgb48(frame) for frame in frames]
    return span, half[3][None], pack_window(half)


def session(model_bytes):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    result = ort.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])
    if result.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("oracle not CPU-only")
    return result


def plans(folder):
    result = {}
    for plan in sorted(folder.glob("*.engine")):
        receipt = json.loads(Path(str(plan) + ".layers.json").read_text())
        model_log = Path(str(plan) + ".build.log").read_text()
        model = Path(re.search(r"Input filename:\s+([^\n]+)", model_log)[1].strip()).resolve()
        inputs = [t for t in receipt["I/O Tensors"] if t["IOMode"] == "Input"]
        outputs = [t for t in receipt["I/O Tensors"] if t["IOMode"] == "Output"]
        inp, out = inputs[0], outputs[0]
        assert len(inputs) == len(outputs) == 1
        for t in (inp, out):
            assert t["DataType"] == "Half" and "kLINEAR" in t["ProfileInfo"][0]["Format"]
        role = "span" if inp["Name"] == "input" else model.stem.rsplit("-", 1)[1]
        assert role not in result
        result[role] = dict(plan=plan, model=model, inp=inp, out=out,
                            layers=Counter(layer["LayerType"] for layer in receipt["Layers"]))
    assert set(result) == {"span", "encode", "bloc0", "bloc1", "bloc2", "conf"}
    return result


def infer(trtexec, desc, value, out):
    out.mkdir()
    inp = desc["inp"]
    dest = out / "input.f16"
    value = np.ascontiguousarray(value, dtype="<f2")
    assert list(value.shape) == inp["Dimensions"] and np.isfinite(value).all()
    value.tofile(dest)
    cmd = [str(trtexec), f"--loadEngine={desc['plan']}",
           f"--shapes={inp['Name']}:{'x'.join(map(str, value.shape))}",
           f"--loadInputs={inp['Name']}:{dest}", "--warmUp=0", "--duration=0", "--iterations=1",
           "--dumpRawBindingsToFile"]
    (out / "command.json").write_text(json.dumps(cmd, indent=2))
    with (out / "infer.log").open("w") as log:
        subprocess.run(cmd, cwd=out, env={**os.environ, "LD_LIBRARY_PATH": str(trtexec.parent)},
                       stdout=log, stderr=subprocess.STDOUT, timeout=90, check=True)
    raw_in, = out.glob("*.input.*.raw")
    raw_out, = out.glob("*.output.*.raw")
    assert digest(raw_in) == digest(dest)
    raw_in.unlink()
    actual = np.fromfile(raw_out, dtype="<f2").reshape(desc["out"]["Dimensions"])
    oracle, = session(fp32.promoted_bytes(str(desc["model"]))).run(None, {inp["Name"]: value.astype(np.float32)})
    assert actual.shape == oracle.shape and np.isfinite(oracle).all()
    oracle.astype("<f4").tofile(out / "oracle.f32")
    return actual, oracle, {"input_sha256": digest(dest), "output_sha256": digest(raw_out),
                            "oracle_sha256": digest(out / "oracle.f32")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trtexec", "plans", "video", "tfix", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir()
    descs = plans(args.plans.resolve())
    capture = {d["inp"]["Name"]: d["inp"]["Dimensions"] for role, d in descs.items()
               if role not in {"span", "encode"}}
    full = session(capture_model(onnx.load(args.tfix), capture).SerializeToString())
    report = {"oracle": "ORT CPU FP32", "ort_version": ort.__version__, "span_min_psnr_db": 55,
              "tfix_min_psnr_db_per_support": 45, "trtexec_sha256": digest(args.trtexec),
              "video_sha256": digest(args.video), "tfix_sha256": digest(args.tfix), "cases": []}
    for first in (24, 72):
        span, encode, window = decoded_window(args.video, first)
        intermediates = dict(zip(capture, full.run(list(capture), {"input": window.astype(np.float32)})))
        for role, desc in descs.items():
            value = span if role == "span" else encode if role == "encode" else intermediates[desc["inp"]["Name"]]
            actual, oracle, hashes = infer(args.trtexec.absolute(), desc, value, args.out / f"{first}-{role}")
            score = metrics(actual, oracle)
            if role == "span":
                psnr, _, nonfinite = ecart(actual, oracle)
                score.update(peak1_psnr_db=float(psnr), eligible=bool(nonfinite == 0 and psnr >= 55))
            else:
                score["eligible"] = bool(not score["nonfinite"] and score["min_psnr_db"] >= 45)
            case = dict(window=first, role=role, plan_sha256=digest(desc["plan"]),
                        model_sha256=digest(desc["model"]), layers=desc["layers"], scores=score, **hashes)
            report["cases"].append(case)
            print(role, first, score, flush=True)
            (args.out / "report.json").write_text(json.dumps(report, indent=2))
    return 0 if all(c["scores"]["eligible"] for c in report["cases"]) else 1


if __name__ == "__main__":
    sys.exit(main())
