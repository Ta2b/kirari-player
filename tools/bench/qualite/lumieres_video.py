#!/usr/bin/env python3
"""Témoin vidéo RGB neutre de lueurs pulsées, pour NVOF et grade HDR réels.

Le décor réel Y8, la caméra et l'amplitude connue par image sont conservés. Le flux
n'est pas fourni : le lecteur doit réellement le calculer. Deux pulses sont
suivis de plusieurs dizaines d'images sans lueur, sous caméra continue.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from lumieres_synthetiques import translate


def amplitudes(count, pulse):
    a = [0] * count
    if pulse:
        for start in (24, 60):
            a[start:start + 6] = [0, 20, 40, 55, 30, 0]
    return a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="luma Y8 960×540 du décor")
    p.add_argument("out", type=Path)
    p.add_argument("--pedestal", type=int, default=40, help="codes ajoutés au décor avant la lueur")
    p.add_argument("--ffmpeg", default="ffmpeg")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    raw = np.fromfile(args.source, dtype=np.uint8)
    if raw.size != 960 * 540 or not 0 <= args.pedestal <= 120:
        p.error("source Y8 960×540 et pedestal 0..120 attendus")
    image = np.clip(raw.reshape(540, 960).astype(float) + args.pedestal, 16, 180)
    y, x = np.indices(image.shape, dtype=float)
    halo = np.exp(-((x - 640) ** 2 + (y - 300) ** 2) / (2 * 45 ** 2))
    count = 96
    dx, dy = 2.3125, -1.09375
    chroma = bytes([128]) * (1920 * 1080 // 2)
    manifest = {"source": str(args.source.resolve()), "source_sha256": hashlib.sha256(raw).hexdigest(),
                "fps": "24000/1001", "geometry": [1920, 1080], "pedestal": args.pedestal,
                "camera_flow_px": [dx, dy], "halo_flow_center": [640, 300], "halo_sigma": 45,
                "frames": count, "scenarios": {}}
    for label, pulse in (("pulse", True), ("control", False)):
        trajectory = amplitudes(count, pulse)
        output = args.out / f"{label}.mkv"
        command = [args.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-f", "rawvideo",
                   "-pixel_format", "yuv420p", "-video_size", "1920x1080", "-framerate", "24000/1001",
                   "-i", "pipe:0", "-an", "-sn", "-c:v", "ffv1", "-threads", "2", "-color_range", "tv",
                   "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(output)]
        with (args.out / f"{label}.log").open("wb") as log:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log) as proc:
                assert proc.stdin is not None
                for index, amplitude in enumerate(trajectory):
                    translated = translate(image + amplitude * halo, index * dx, index * dy)
                    gray = np.rint(np.clip(translated, 16, 235)).astype(np.uint8)
                    luma = np.repeat(np.repeat(gray, 2, axis=0), 2, axis=1)
                    proc.stdin.write(luma.tobytes())
                    proc.stdin.write(chroma)
                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError(f"FFmpeg a refusé {label}")
        with output.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest["scenarios"][label] = {"amplitude_codes": trajectory, "sha256": sha, "command": command}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
