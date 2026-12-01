"""Vérifie les entrées FP16 RIFE 4.25 sans initialiser de GPU."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path, shape):
    require(path.stat().st_size == int(np.prod(shape)) * 2, f"Taille incohérente : {path}")
    return np.memmap(path, dtype="<f2", mode="r", shape=shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("oracle_p010", type=Path)
    parser.add_argument("fixtures", type=Path)
    args = parser.parse_args()
    w, h, padded = 1920, 1080, 1088
    top = 4
    rgb_shape = (3, h, w)
    pair_shape = (11, padded, w)
    paths = {name: args.fixtures / f"{name}.f16" for name in ("A", "B", "both", "times", "next")}
    rgb = {name: read(paths[name], rgb_shape) for name in ("A", "B")}
    pairs = {name: read(paths[name], pair_shape) for name in ("both", "times", "next")}
    for name, image in rgb.items():
        require(np.isfinite(image).all(), f"RGB FP16 non fini : {name}")
    require(not np.array_equal(rgb["A"].view("<u2"), rgb["B"].view("<u2")), "RGB A et B identiques")

    both = pairs["both"]
    for first, name in ((0, "A"), (3, "B")):
        planes = both[first:first + 3]
        require(np.array_equal(planes[:, top:top + h].view("<u2"), rgb[name].view("<u2")),
                f"Fenêtre active différente : {name}")
        require(not np.any(planes[:, :top].view("<u2")) and not np.any(planes[:, top + h:].view("<u2")),
                f"Bords noirs différents : {name}")
    require(np.all(both[6] == np.float16(.5)), "Temps de base différent")
    # Oracle de grille vectorisé indépendant du port C++.
    x = (2 * np.arange(w, dtype=np.float32) / np.float32(w - 1) - 1).astype("<f2")
    y = (2 * np.arange(padded, dtype=np.float32) / np.float32(padded - 1) - 1).astype("<f2")
    require(np.all(both[7].view("<u2") == x.view("<u2")[None, :])
            and np.all(both[8].view("<u2") == y.view("<u2")[:, None]), "Maillage différent")
    require(np.all(both[9] == np.float16(np.float32(2) / np.float32(w - 1)))
            and np.all(both[10] == np.float16(np.float32(2) / np.float32(padded - 1))), "Pas différent")
    scalar = 6 * padded * w
    changed = np.flatnonzero(both.view("<u2").ravel() != pairs["times"].view("<u2").ravel())
    require(changed.tolist() == [scalar] and pairs["times"][6, 0, 0] == np.float16(.75),
            "Facteur de temps scalaire différent")
    following = pairs["next"].view("<u2")
    original = both.view("<u2")
    require(np.array_equal(following[:3], original[3:6])
            and np.array_equal(following[3:6], original[:3])
            and np.array_equal(following[6:], original[6:]), "Paire de réutilisation différente")

    meta = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=pts_time:stream=profile,width,height,pix_fmt,color_range,color_space,color_transfer,color_primaries,chroma_location",
        "-of", "json", str(args.clip),
    ])
    report = json.loads(meta)
    pts = [int(Decimal(f["pts_time"]) * 1_000_000) for f in report["frames"][:2]]
    require(pts == [0, 200_000], "PTS de la paire P010 différents")
    stream, = report["streams"]
    require(stream == {"profile": "Main 10", "width": w, "height": h, "pix_fmt": "yuv420p10le",
                       "color_range": "tv", "color_space": "bt2020nc", "color_transfer": "smpte2084",
                       "color_primaries": "bt2020", "chroma_location": "left"},
            "Propriétés HEVC/P010 différentes")
    print(json.dumps({
        "schema": 1, "gpu_accessed": False, "source_video": str(args.clip), "source_video_sha256": digest(args.clip),
        "source_p010_sha256": digest(args.oracle_p010), "profile": stream,
        "rgb_oracle": "kirari::kernels::ref::yuv_to_rgb, Spline36 puis binary16 RTE",
        "rgb_shape": list(rgb_shape), "input_shape": list(pair_shape), "input_dtype": "<f2",
        "active_window_xywh": [0, top, w, h],
        "frames": {name: {"pts_us": p, "sha256": digest(paths[name])} for name, p in zip(("A", "B"), pts, strict=True)},
        "cases": {
            name: {"pair": pair, "pts_us": timestamps, "time": t, "input_sha256": digest(paths[name])}
            for name, pair, timestamps, t in (("both", ["A", "B"], pts, .5), ("times", ["A", "B"], pts, .75),
                                               ("next", ["B", "A"], pts[::-1], .5))
        },
        "reuse": {"times_scalar_planar_index": scalar, "next_a_equals_previous_b": True,
                  "next_order": "B→A synthétique"},
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
