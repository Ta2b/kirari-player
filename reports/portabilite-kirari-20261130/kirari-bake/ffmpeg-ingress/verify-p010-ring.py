"""Contrôle du P010 contre le décodage planaire et oracle indépendant du ring."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("--gpu", type=Path, help="Répertoire contenant image-0.rgba16 et image-1.rgba16")
    args = parser.parse_args()
    w, h = 1920, 1080
    n = w * h
    packed = np.fromfile(args.oracle, dtype="<u2").reshape(2, n * 3 // 2)
    if np.any(packed & 63):
        raise ValueError("remplissage P010 non nul")
    direct = subprocess.check_output([
        "ffmpeg", "-v", "error", "-hwaccel", "none", "-i", str(args.clip), "-map", "0:v:0",
        "-frames:v", "2", "-fps_mode", "passthrough", "-pix_fmt", "yuv420p10le", "-f", "rawvideo", "-",
    ])
    planar = np.frombuffer(direct, dtype="<u2").reshape(packed.shape)
    rows = []
    for i, words in enumerate(planar):
        y = words[:n].reshape(h, w)
        u = words[n:n + n // 4].reshape(h // 2, w // 2)
        v = words[n + n // 4:].reshape(u.shape)
        raw_uv = (packed[i, n:] >> 6).reshape(h // 2, w // 2, 2)
        if not (np.array_equal(packed[i, :n] >> 6, y.ravel())
                and np.array_equal(raw_uv[..., 0], u) and np.array_equal(raw_uv[..., 1], v)):
            raise ValueError(f"les plans décodés de l'image {i} diffèrent du P010")
        result = np.empty((h, w, 4), dtype="<u2")
        result[..., 3] = 65535
        for c, plane in enumerate((y, u.repeat(2, axis=0).repeat(2, axis=1),
                                   v.repeat(2, axis=0).repeat(2, axis=1))):
            positive = np.maximum(plane.astype(np.int32) - 512, 0)
            result[..., c] = (positive * 65535 + 256) // 512
        row = {"frame": i, "unpacked_yuv_words": words.size, "unpacked_yuv_difference": 0,
               "expected_rgba16_words": result.size,
               "expected_rgba16_sha256": hashlib.sha256(result.tobytes()).hexdigest()}
        if args.gpu:
            actual = np.fromfile(args.gpu / f"image-{i}.rgba16", dtype="<u2").reshape(result.shape)
            error = np.abs(actual.astype(np.int32) - result.astype(np.int32))
            row["gpu_rgba16_difference"] = int(np.count_nonzero(error))
            row["gpu_rgba16_max_code_error"] = int(np.max(error))
            if row["gpu_rgba16_max_code_error"] > 1 or np.any(error[..., 3]):
                raise ValueError(f"le ring diffère pour l'image {i} : {row}")
        rows.append(row)
    print(json.dumps({"width": w, "height": h, "frames": rows}, indent=2))


if __name__ == "__main__":
    main()
