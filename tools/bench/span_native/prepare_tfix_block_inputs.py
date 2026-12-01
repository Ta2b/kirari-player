"""Entrées réelles B2/confiance TemporalFix, graphe source promu FP32, CPU seulement.

La conversion FFmpeg RVB48 native est un oracle de matière source (pas un dump
du noyau d'ingestion Kirari). La réduction demi-taille reproduit précisément le
pool 2×2 des pixels FP16 déjà ingérés, sans redimensionnement vidéo générique.
Le mode par défaut ne lance pas ORT ; --execute est explicite.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

from prepare_rife_block_inputs import capture_model
from qualify_trt import digest, write_json


ROLES = {
    "/aligner/blocks.2/Concat_output_0": ("bloc2", 26),
    "/conf_head/Concat_output_0": ("conf", 25),
}
MAX_BYTES = 150 * 1024 * 1024
WINDOW = 7


def pool_rgb48(rgb):
    """RVB48 HWC→FP16 RGB CHW natif, puis pool 2×2 avec mêmes arrondis que pool_kernel."""
    if rgb.dtype != np.dtype("<u2") or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("image RGB48 HWC little endian attendue")
    if rgb.shape[0] % 2 or rgb.shape[1] % 2:
        raise ValueError("taille native paire requise pour le pool 2×2")
    source = (rgb.transpose(2, 0, 1).astype(np.float32) / np.float32(65535)).astype("<f2")
    half = source.astype(np.float32)
    # Même ordre que tfix_fused_kernels.cu::pool_kernel, conversion avant ET après la somme.
    value = ((half[:, 0::2, 0::2] + half[:, 0::2, 1::2]) + half[:, 1::2, 0::2]) + half[:, 1::2, 1::2]
    return np.ascontiguousarray(value * np.float32(.25), dtype="<f2")


def pack_window(frames):
    """[frame0 R,G,B, frame1 R,G,B, …, frame6 R,G,B], pas [R0…R6,G0…]."""
    if len(frames) != WINDOW or any(f.dtype != np.dtype("<f2") or f.ndim != 3 or f.shape[0] != 3
                                    or f.shape != frames[0].shape for f in frames):
        raise ValueError("sept sources RGB CHW FP16 de même forme attendues")
    h, w = frames[0].shape[1:]
    return np.ascontiguousarray(np.stack(frames, axis=0).reshape(1, WINDOW * 3, h, w), dtype="<f2")


def array_digest(value):
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast("B")).hexdigest()


def inspect_pieces(paths, height, width):
    pieces = {}
    for path in paths:
        graph = onnx.load(path).graph
        if len(graph.input) != 1:
            raise ValueError(f"{path} : une entrée requise")
        tensor = graph.input[0]
        if tensor.name not in ROLES or tensor.name in pieces:
            raise ValueError(f"{path} : entrée B2/conf inconnue ou répétée ({tensor.name})")
        role, channels = ROLES[tensor.name]
        shape = [d.dim_value for d in tensor.type.tensor_type.shape.dim]
        expected = [6, channels, (height + 1) // 2, (width + 1) // 2]
        if tensor.type.tensor_type.elem_type != TensorProto.FLOAT16 or shape != expected:
            raise ValueError(f"{path} : FP16 NCHW {expected} attendu, {shape} lu")
        pieces[tensor.name] = {"role": role, "piece": str(path.resolve()), "shape": shape,
                               "bytes": math.prod(shape) * 2, "piece_sha256": digest(path)}
    return pieces


def inspect_source(model, height=None, width=None):
    inputs = model.graph.input
    if len(inputs) != 1 or inputs[0].name != "input" or inputs[0].type.tensor_type.elem_type != TensorProto.FLOAT16:
        raise ValueError("graphe source FP16 à une entrée 'input' attendu")
    dims = inputs[0].type.tensor_type.shape.dim
    if len(dims) != 4 or dims[0].dim_value != 1 or dims[1].dim_value != WINDOW * 3:
        raise ValueError("source TemporalFix [1,21,H,W] attendue")
    if (height is not None and dims[2].dim_value not in (0, height)) or \
       (width is not None and dims[3].dim_value not in (0, width)):
        raise ValueError("taille statique du modèle source incompatible avec le réseau demi-taille")
    return inputs[0].name


def verify_piece_weights(source, paths):
    """Refuse un bloc dérivé d'une autre variante (s2/s3), même si les noms/formes correspondent."""
    original = {tensor.name: tensor for tensor in source.graph.initializer}
    for path in paths:
        graph = onnx.load(path).graph
        if not graph.initializer:
            raise ValueError(f"{path} : bloc sans poids")
        for tensor in graph.initializer:
            expected = original.get(tensor.name)
            if expected is None or tensor.data_type != expected.data_type or tensor.dims != expected.dims or \
               numpy_helper.to_array(tensor).tobytes() != numpy_helper.to_array(expected).tobytes():
                raise ValueError(f"{path} : poids {tensor.name} divergent du modèle source")


def disk_budget(pieces, count, limit=MAX_BYTES):
    if count not in (1, 2):
        raise ValueError("une ou deux fenêtres seulement")
    output = sum(piece["bytes"] for piece in pieces.values()) * count
    if output > limit:
        raise ValueError(f"{output / 2**20:.2f} Mio de dumps > {limit / 2**20:.2f} Mio ; "
                         "prendre une seule fenêtre ou un seul rôle pour deux fenêtres")
    return output


def probe_video(video, height, width):
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_frames",
               "-show_entries", "stream=width,height,pix_fmt,color_space,color_range,color_transfer,"
               "color_primaries,chroma_location,time_base:frame=best_effort_timestamp,best_effort_timestamp_time",
               "-of", "json", str(video)]
    info = json.loads(subprocess.check_output(command))
    if len(info["streams"]) != 1:
        raise ValueError("un flux vidéo unique attendu")
    stream = info["streams"][0]
    if (stream["height"], stream["width"]) != (height * 2, width * 2):
        raise ValueError("la matière native doit faire exactement deux fois la taille réseau ; pas de resize")
    if stream.get("color_space") != "bt709" or stream.get("color_range") != "tv" or \
       stream.get("pix_fmt") not in ("yuv420p10le", "yuv420p"):
        raise ValueError("périmètre de l'oracle : vidéo YUV420p(/10) BT.709 limitée attestée")
    stamps = info["frames"]
    ticks = [int(stamp["best_effort_timestamp"]) for stamp in stamps]
    if not ticks or any(b <= a for a, b in zip(ticks, ticks[1:])):
        raise ValueError("PTS strictement croissants requis")
    return stream, stamps


def decode_command(video, first):
    # Conversion couleur à la taille native, pas d'agrandissement/réduction.
    select = f"select=between(n\\,{first}\\,{first + WINDOW - 1})"
    return ["ffmpeg", "-v", "error", "-threads", "2", "-filter_threads", "2", "-i", str(video), "-map", "0:v:0", "-vf",
            select + ",scale=iw:ih:in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb48le",
            "-fps_mode", "passthrough", "-frames:v", str(WINDOW), "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"]


def decode_window(video, first, h, w):
    command = decode_command(video, first)
    raw = subprocess.check_output(command)
    expected = WINDOW * (h * 2) * (w * 2) * 3 * 2
    if len(raw) != expected:
        raise RuntimeError(f"décodage incomplet : {len(raw)} != {expected} octets")
    rgb = np.frombuffer(raw, dtype="<u2").reshape(WINDOW, h * 2, w * 2, 3)
    sources = [pool_rgb48(frame) for frame in rgb]
    return command, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--piece", type=Path, action="append", required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=960, help="largeur réseau demi-taille")
    parser.add_argument("--height", type=int, default=540, help="hauteur réseau demi-taille")
    parser.add_argument("--first", type=int, action="append", help="premier indice de fenêtre (0 par défaut)")
    parser.add_argument("--threads", type=int, default=2, help="threads CPU ORT, aucun EP GPU")
    parser.add_argument("--execute", action="store_true", help="lancer réellement ORT et écrire les dumps")
    args = parser.parse_args()
    firsts = args.first if args.first is not None else [0]
    if args.width <= 0 or args.height <= 0 or args.threads <= 0 or min(firsts) < 0 or len(set(firsts)) != len(firsts):
        parser.error("taille/threads/indices invalides")
    pieces = inspect_pieces(args.piece, args.height, args.width)
    output_bytes = disk_budget(pieces, len(firsts))
    source = onnx.load(args.model)
    name = inspect_source(source, args.height, args.width)
    verify_piece_weights(source, args.piece)
    capture = capture_model(source, {key: piece["shape"] for key, piece in pieces.items()})
    onnx.checker.check_model(capture)
    video = args.video.resolve()
    stream, stamps = probe_video(video, args.height, args.width)
    if max(firsts) + WINDOW > len(stamps):
        parser.error("la fenêtre dépasse les PTS décodables")
    manifest = {"model": str(args.model.resolve()), "model_sha256": digest(args.model), "video": str(video),
                "video_sha256": digest(video), "stream": stream, "network_size": [args.width, args.height],
                "capture": "graphe source promu FP32 ; sortie de chaque tap arrondie une fois FP16",
                "conversion": "FFmpeg RGB48 natif (pas bit-identique ingestion GPU/chroma/deband Kirari), "
                              "RGB / 65535 → F16 → pool 2x2 FP32 somme séquentielle → F16",
                "window_order": "[1,21,H,W] = 7 sources chronologiques, RGB par source, centre rang 3",
                "output_bytes": output_bytes, "pieces": pieces, "windows": []}
    for first in firsts:
        manifest["windows"].append({"first": first, "center": first + 3,
                                    "indices": list(range(first, first + WINDOW)),
                                    "pts": stamps[first:first + WINDOW], "decode": decode_command(video, first)})
    if not args.execute:
        print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
        return

    # Pas de création de session/EP GPU ni d'inférence dans le mode plan.
    import onnxruntime as ort

    args.out.mkdir(parents=True, exist_ok=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(capture.SerializeToString(), options, providers=["CPUExecutionProvider"])
    if sess.get_providers() != ["CPUExecutionProvider"] or sess.get_inputs()[0].name != name:
        raise RuntimeError("EP ou entrée CPU inattendue")
    manifest.update({"providers": sess.get_providers(), "ort_version": ort.__version__, "threads": args.threads})
    for window in manifest["windows"]:
        _, frames = decode_window(video, window["first"], args.height, args.width)
        value = pack_window(frames)
        window["source_half_sha256"] = [array_digest(frame) for frame in frames]
        window["window_half_sha256"] = array_digest(value)
        del frames
        results = sess.run(list(pieces), {name: value.astype(np.float32)})
        del value
        window["inputs"] = []
        for (key, piece), result in zip(pieces.items(), results):
            if list(result.shape) != piece["shape"] or not np.isfinite(result).all():
                raise RuntimeError(f"{key} : capture invalide {result.shape}")
            half = np.ascontiguousarray(result, dtype="<f2")
            if not np.isfinite(half).all():
                raise RuntimeError(f"{key} : overflow après cast FP16")
            destination = args.out / f"{piece['role']}-first{window['first']:03}.input.f16"
            half.tofile(destination)
            window["inputs"].append({"name": key, "role": piece["role"], "shape": piece["shape"],
                                     "input": destination.name, "input_sha256": digest(destination),
                                     "bytes": destination.stat().st_size})
        del results
    write_json(args.out / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
