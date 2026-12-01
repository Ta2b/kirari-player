#!/usr/bin/env python3
"""Construit des témoins photométriques sur un décor réel, avec flux oracle.

Pas de NVOF : les vecteurs sont la translation imposée (S10.5), de coût constant.
La série pulsée et ses contrôles partagent caméra, décor, interpolation et quantification.
Le fichier source est un luma Y8 960×540 de l'archive du banc, sans distribution de média.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def translate(image, dx, dy):
    y, x = np.indices(image.shape, dtype=float)
    x = np.clip(x - dx, 0, image.shape[1] - 1)
    y = np.clip(y - dy, 0, image.shape[0] - 1)
    left, top = x.astype(int), y.astype(int)
    right, bottom = np.minimum(left + 1, image.shape[1] - 1), np.minimum(top + 1, image.shape[0] - 1)
    fx, fy = x - left, y - top
    return ((1 - fy) * ((1 - fx) * image[top, left] + fx * image[top, right])
            + fy * ((1 - fx) * image[bottom, left] + fx * image[bottom, right]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("sortie", type=Path)
    args = parser.parse_args()
    raw = np.fromfile(args.source, dtype=np.uint8)
    if raw.size != 960 * 540:
        parser.error("source Y8 attendue : 960×540")
    image = raw.reshape(540, 960).astype(float)
    y, x = np.indices(image.shape, dtype=float)
    halo = np.exp(-((x - 640) ** 2 + (y - 300) ** 2) / (2 * 45 ** 2))
    scenarios = {"sans-effet": [0] * 6, "halo-fixe": [35] * 6,
                 "halo-pulse": [0, 20, 40, 55, 30, 0], "exposition": [0, 6, 12, 18, 24, 30]}
    args.sortie.mkdir(parents=True, exist_ok=True)
    manifest = {"source": str(args.source.resolve()), "camera_px": [2.3125, -1.09375],
                "halo_centre": [640, 300], "halo_sigma": 45,
                "flux": "oracle S10.5 constant, coût 10 ; pas une mesure NVOF", "scenarios": scenarios}
    (args.sortie / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    for name, amplitudes in scenarios.items():
        folder = args.sortie / name
        folder.mkdir(exist_ok=True)
        dx, dy = manifest["camera_px"]
        for k, amplitude in enumerate(amplitudes):
            lit = image + amplitude * (1 if name == "exposition" else halo)
            translated = translate(lit, k * dx, k * dy)
            np.rint(np.clip(translated, 0, 255)).astype(np.uint8).tofile(folder / f"{k}.y")
        flow = np.empty((135, 240, 2), dtype="<i2")
        flow[:, :, 0], flow[:, :, 1] = round(dx * 32), round(dy * 32)
        cost = np.full((135, 240), 10, dtype=np.uint8)
        tasks = []
        for k in range(5):
            (folder / f"{k}.flux").write_bytes(flow.tobytes() + cost.tobytes())
            paths = [folder / f"{k}.y", folder / f"{k + 1}.y", folder / f"{k}.flux", folder / f"{k}.carte"]
            tasks.append("960\t540\t" + "\t".join(str(p.resolve()) for p in paths) + "\n")
        (folder / "tasks.tsv").write_text("".join(tasks))


if __name__ == "__main__":
    main()
