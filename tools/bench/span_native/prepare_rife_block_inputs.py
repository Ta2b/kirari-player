"""Extraire les entrées des blocs RIFE sur une paire réelle via le graphe FP32 CPU."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

from justesse_cpu import fp32  # référence commune au banc de qualité
from modeles import pad, rife_input
from sources import frames
from qualify_trt import digest, write_json


def capture_model(model, outputs):
    result = fp32.promote(model)
    produced = {name for node in result.graph.node for name in node.output}
    if not set(outputs).issubset(produced):
        raise ValueError(f"sorties intermédiaires absentes : {set(outputs) - produced}")
    del result.graph.output[:]
    result.graph.output.extend(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
                               for name, shape in outputs.items())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--piece", type=Path, action="append", required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--frame-a", type=int, default=0)
    parser.add_argument("--frame-b", type=int, default=2)
    parser.add_argument("--time", type=float, default=.5, help="instant fractionnaire entre les deux sources")
    if (args := parser.parse_args()).frame_a < 0 or args.frame_b <= args.frame_a:
        parser.error("indices A/B invalides")
    if not 0 < args.time < 1:
        parser.error("l'instant doit être strictement entre 0 et 1")
    args.out.mkdir(parents=True, exist_ok=False)
    pieces = {}
    for path in args.piece:
        model = onnx.load(path)
        if len(model.graph.input) != 1:
            raise RuntimeError(f"{path} : une entrée requise")
        tensor = model.graph.input[0]
        shape = [d.dim_value for d in tensor.type.tensor_type.shape.dim]
        if tensor.type.tensor_type.elem_type != TensorProto.FLOAT16 or len(shape) != 4 or min(shape) <= 0:
            raise RuntimeError(f"{path} : entrée FP16 NCHW statique attendue")
        pieces[tensor.name] = (path, shape)
    video = str(args.video.resolve())
    images = frames(video, (args.width, args.height), args.frame_b + 1)
    a, b = (pad(images[i])[0] for i in (args.frame_a, args.frame_b))
    source = onnx.load(args.model)
    planes = source.graph.input[0].type.tensor_type.shape.dim[1].dim_value
    value = rife_input(a, b, args.time, planes).astype(np.float16).astype(np.float32)
    capture = capture_model(source, {name: shape for name, (_, shape) in pieces.items()})
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(capture.SerializeToString(), options, providers=["CPUExecutionProvider"])
    results = sess.run(list(pieces), {sess.get_inputs()[0].name: value})
    stamps = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=best_effort_timestamp_time",
        "-read_intervals", f"%+#{args.frame_b + 1}", "-of", "json", video]))["frames"]
    manifest = {"model": str(args.model.resolve()), "model_sha256": digest(args.model), "video": video,
                "video_sha256": digest(args.video), "size": [args.width, args.height], "time": args.time,
                "frames": [args.frame_a, args.frame_b],
                "pts": [stamps[i]["best_effort_timestamp_time"] for i in (args.frame_a, args.frame_b)],
                "providers": sess.get_providers(), "ort_version": ort.__version__, "inputs": []}
    for (name, (path, shape)), result in zip(pieces.items(), results):
        half = result.astype("<f2")
        if list(half.shape) != shape or not np.isfinite(half).all():
            raise RuntimeError(f"{name} : sortie invalide {half.shape}, attendu {shape}")
        destination = args.out / f"{path.stem}.input.f16"
        half.tofile(destination)
        manifest["inputs"].append({"name": name, "shape": shape, "piece": str(path.resolve()),
                                   "piece_sha256": digest(path), "input": destination.name,
                                   "input_sha256": digest(destination)})
    write_json(args.out / "manifest.json", manifest)
    print(manifest, flush=True)


if __name__ == "__main__":
    main()
