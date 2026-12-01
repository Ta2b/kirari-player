"""Une entrée SPAN RGB NCHW f32 little-endian, et sa provenance."""

import argparse
from array import array
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def synthetic(h, w):
    # Fractions dyadiques, mêmes octets sans dépendre de libm ; grille, ruptures et bords.
    values = array("f", (((17 * x * (c + 1) + 29 * y + 101 * c
                         + 512 * ((x // 13 + y // 7) % 2)) % 1024) / 1024
                         for c in range(3) for y in range(h) for x in range(w)))
    if values.itemsize != 4:
        raise ValueError("float natif non compatible")
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def video_frame(path, pts, h, w):
    command = ["ffmpeg", "-v", "error", "-threads", "1", "-filter_threads", "1", "-ss", pts,
               "-i", str(path), "-map", "0:v:0", "-frames:v", "1", "-vf", f"scale={w}:{h}",
               "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-"]
    raw = subprocess.check_output(command)
    n = h * w * 4
    if len(raw) != 3 * n:
        raise ValueError("aucune image complète au PTS demandé")
    return raw[2*n:] + raw[:2*n], command


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def cpu_oracle(path, model, data, h, w):
    import numpy as np

    spec = importlib.util.spec_from_file_location("span_justesse_cpu", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    entry = np.frombuffer(data, dtype="<f4").astype("<f2").reshape(1, 3, h, w)
    result = module.reference(model, entry)
    if result.shape != (1, 3, 2*h, 2*w) or not np.isfinite(result).all():
        raise ValueError("sortie non finie ou forme FP32 inattendue")
    return {"shape": result.shape, "nonfinite": 0,
            "sha256_le_f32": hashlib.sha256(result.astype("<f4").tobytes()).hexdigest()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("height", type=int)
    cli.add_argument("width", type=int)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--video", type=Path)
    cli.add_argument("--pts")
    cli.add_argument("--oracle", type=Path)
    cli.add_argument("--model", type=Path)
    args = cli.parse_args()
    h, w = args.height, args.width
    if min(h, w) < 2 or h % 2 or w % 2 or h*w > 1920*1080:
        cli.error("forme paire, entre 2×2 et 1920×1080 pixels")
    if (args.video is None) != (args.pts is None) or (args.oracle is None) != (args.model is None):
        cli.error("options groupées : vidéo/PTS et oracle/modèle")
    evidence = {"height": h, "width": w, "format": "RGB NCHW f32le"}
    if args.video is None:
        data = synthetic(h, w)
    else:
        data, command = video_frame(args.video, args.pts, h, w)
        evidence.update(video_sha256=digest(args.video), command=command)
    evidence.update(input_sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    if args.oracle is not None:
        evidence.update(model_sha256=digest(args.model),
                        oracle_ORT_FP32=cpu_oracle(args.oracle, args.model, data, h, w))
    args.destination.write_bytes(data)
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
