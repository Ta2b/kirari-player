#!/usr/bin/env python3
"""Compare la paire GMFlow du lecteur à l'ONNX sur les mêmes pixels, jusqu'à la fusion RVB.

Les entrées sont les ONNX de paire et de fusion préparés par Kirari à taille fixe.
Chaque --sorties pointe vers les 14 tenseurs par capture de kirari_zml_gmflow_check.
La référence ONNX et tous les candidats utilisent le même splat FP32 et la même fusion CPU.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from serie import essai_exclusif


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def splat(source, motion, time):
    channels, h, w = source.shape[1:]
    dx, dy, metric = motion[0].astype(np.float32)
    y, x = np.indices((h, w), np.float32)
    tx, ty = x + time * dx, y + time * dy
    ix, iy = np.floor(tx).astype(np.int32), np.floor(ty).astype(np.int32)
    east, south = tx - ix.astype(np.float32), ty - iy.astype(np.float32)
    west, north = (ix + 1).astype(np.float32) - tx, (iy + 1).astype(np.float32) - ty
    metric_weight = np.exp(np.clip(metric, -10.0, 10.0) * time)
    pixels = source[0].astype(np.float32).reshape(channels, -1).T
    values = np.zeros((h * w, channels), np.float32)
    coverage = np.zeros(h * w, np.float32)
    for sx, sy, weights in ((0, 0, west * north), (1, 0, east * north),
                            (0, 1, west * south), (1, 1, east * south)):
        col, row = ix + sx, iy + sy
        valid = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        dest = row[valid] * w + col[valid]
        weight = (weights * metric_weight)[valid]
        np.add.at(coverage, dest, weight)
        np.add.at(values, dest, pixels[valid.ravel()] * weight[:, None])
    return (values / (coverage[:, None] + np.float32(1e-7))).T.reshape(1, channels, h, w).astype(np.float16)


def render(fusion, pair):
    half = np.float32(0.5)
    feeds = {"half0": pair["half0"], "half1": pair["half1"], "time": np.full((1, 1, 1, 1), half, np.float16)}
    for side in range(2):
        rgb = pair[f"half{side}"]
        for level in (1, 2, 3):
            source = (np.concatenate((rgb, pair[f"feature{side}_1"]), axis=1) if level == 1
                      else pair[f"source{side}_{level}"])
            feeds[f"warped{side}_{level}"] = splat(source, pair[f"motion{side}_{level}"], half)
    output, = fusion.run(None, {spec.name: feeds[spec.name] for spec in fusion.get_inputs()})
    if not np.all(np.isfinite(output)):
        raise ValueError("sortie de fusion non finie")
    return output


def tensor(path, shape):
    value = np.memmap(path, dtype="<f2", mode="r")
    if value.size != np.prod(shape) or not np.all(np.isfinite(value)):
        raise ValueError(f"capture FP16 de forme {shape} attendue dans {path}")
    return value.reshape(shape)


def compare(a, b, height):
    if a.shape != b.shape or height < 1 or height > a.shape[2]:
        raise ValueError("format de rendu incompatible")
    first = (a.shape[2] - height) // 2
    diff = a[:, :, first:first + height].astype(np.float32) - b[:, :, first:first + height].astype(np.float32)
    mse = np.mean(diff ** 2, dtype=np.float64)
    return {"psnr_db": float(-10 * np.log10(mse)) if mse else "inf",
            "rms": float(np.sqrt(mse)), "maximum": float(np.max(np.abs(diff)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("paire", "fusion", "rapport"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--capture", type=Path, action="append", required=True, help="frames.f16 dans l'ordre des captures")
    parser.add_argument("--sorties", type=Path, action="append", required=True, help="dossier de N-* .f16 du vérificateur de paire")
    parser.add_argument("--hauteur-visible", type=int, help="retirer le remplissage centré du lecteur avant le PSNR")
    args = parser.parse_args()
    with essai_exclusif():
        pair, fusion = session(args.paire), session(args.fusion)
    input_spec, = pair.get_inputs()
    shape = input_spec.shape
    if (input_spec.type != "tensor(float16)" or len(shape) != 4 or shape[:2] != [1, 6]
            or not all(isinstance(d, int) and d > 0 for d in shape)):
        parser.error("l'ONNX de paire doit avoir une entrée FP16 de forme fixe 1×6×H×W")
    names = [output.name for output in pair.get_outputs()]
    height = shape[2] if args.hauteur_visible is None else args.hauteur_visible
    if not 1 <= height <= shape[2]:
        parser.error("la hauteur visible doit être comprise entre 1 et la hauteur du tenseur")
    report = []
    for index, file in enumerate(args.capture):
        with essai_exclusif():
            reference = dict(zip(names, pair.run(None, {input_spec.name: tensor(file, shape)}), strict=True))
            if len(reference) != 14 or not all(np.all(np.isfinite(v)) for v in reference.values()):
                raise ValueError("la paire ONNX doit rendre quatorze tenseurs finis")
            rgb = render(fusion, reference)
            values = {}
            for directory in args.sorties:
                candidate = {n: tensor(directory / f"{index}-{n}.f16", ref.shape) for n, ref in reference.items()}
                values[str(directory)] = compare(render(fusion, candidate), rgb, height)
            report.append({"capture": str(file), "comparaisons_onnx": values})
    with args.rapport.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
        out.write("\n")


if __name__ == "__main__":
    main()
