#!/usr/bin/env python3
"""Triplet réel RGB planaire FP16 et PTS pour gmfss_same_route (préparation CPU seule)."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=2, help="index de la première image, base zéro")
    args = parser.parse_args()
    if args.first < 0 or not args.source.is_file() or args.output.exists():
        parser.error("source régulière, premier index positif et sortie neuve attendus")
    probe_cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_frames",
                 "-show_entries", "stream=width,height,time_base,color_space,color_range,color_transfer,color_primaries:frame=pts,best_effort_timestamp",
                 "-of", "json", str(args.source.resolve())]
    probe = json.loads(subprocess.check_output(probe_cmd))
    stream, = probe["streams"]
    width, height = stream["width"], stream["height"]
    if (width, height) != (1920, 1080):
        raise ValueError("le banc attend la source réelle 1920×1080, aucun redimensionnement silencieux")
    triplet = probe["frames"][args.first:args.first + 3]
    pts = [int(frame["pts"]) for frame in triplet]
    if len(pts) != 3 or not pts[0] < pts[1] < pts[2] or any(
            int(frame["best_effort_timestamp"]) != pt for frame, pt in zip(triplet, pts, strict=True)):
        raise ValueError("triplet décodé incomplet ou PTS ambigu")
    select = f"select=between(n\\,{args.first}\\,{args.first + 2})"
    decode_cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(args.source.resolve()), "-map", "0:v:0",
                  "-an", "-sn", "-dn", "-vf", select, "-fps_mode", "passthrough", "-frames:v", "3",
                  "-pix_fmt", "gbrpf32le", "-f", "rawvideo", "pipe:1"]
    raw = subprocess.check_output(decode_cmd)
    decoded = np.frombuffer(raw, dtype="<f4")
    if decoded.size != 3 * 3 * height * width or not np.isfinite(decoded).all():
        raise ValueError("décodage RGB planaire non fini ou incomplet")
    # gbrpf32le contient G, B, R, alors que gmfss_frames consomme R, G, B.
    images = decoded.reshape(3, 3, height, width)
    args.output.mkdir(parents=True, exist_ok=False)
    receipts = []
    for name, rgb, pt in zip("ABC", images, pts, strict=True):
        # Aucun resize, aucun modèle participant au décodage ; même fichier pour tous les bras.
        data = np.ascontiguousarray(rgb[[2, 0, 1]], dtype="<f2")
        if not np.isfinite(data).all():
            raise ValueError("conversion FP16 non finie")
        path = args.output / f"{name}.f16"
        data.tofile(path)
        receipts.append({"file": path.name, "sha256": digest(path), "pts": pt,
                         "min": float(data.min()), "max": float(data.max())})
    if len({r["sha256"] for r in receipts}) != 3:
        raise ValueError("triplet nul : au moins deux images décodées sont exactement identiques")
    receipt = {"source": str(args.source.resolve()), "source_sha256": digest(args.source),
               "first": args.first, "stream": stream, "shape": [1, 3, height, width], "dtype": "<f2",
               "probe": probe_cmd, "decode": decode_cmd, "frames": receipts,
               "scope": "RGB FFmpeg SDR signé par PTS, pas oracle couleur du lecteur"}
    (args.output / "inputs.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
