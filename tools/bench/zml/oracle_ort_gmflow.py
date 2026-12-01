#!/usr/bin/env python3
"""Mesure la sensibilité de la référence CPU d'une paire GMFSS aux optimisations ORT."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from rendu_gmflow import compare, render, session, tensor
from serie import essai_exclusif


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def cpu_pair(model, frames, level, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.log_severity_level = 3
    if level is not None:
        options.graph_optimization_level = level
    pair = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    entry, = pair.get_inputs()
    if entry.shape != list(frames.shape) or entry.type != "tensor(float16)":
        raise ValueError(f"capture incompatible avec {entry.shape} {entry.type}")
    values = pair.run(None, {entry.name: frames})
    if len(values) != 14 or not all(np.isfinite(v).all() for v in values):
        raise ValueError("quatorze sorties finies attendues")
    return dict(zip((v.name for v in pair.get_outputs()), values, strict=True))


def deltas(a, b):
    diff = a.astype(np.float32) - b.astype(np.float32)
    return {"rms": float(np.sqrt(np.mean(diff * diff, dtype=np.float64))),
            "maximum": float(np.max(np.abs(diff))), "fraction_differente": float(np.mean(diff != 0))}


def pair_deltas(a, b):
    result = {}
    for key in a:
        if key.startswith("motion"):
            if a[key].shape[1] != 3:
                raise ValueError(f"trois plans attendus dans {key}")
            result[key] = {plane: deltas(a[key][0, i], b[key][0, i])
                           for i, plane in enumerate(("dx", "dy", "metrique"))}
        else:
            result[key] = deltas(a[key], b[key])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("paire", "fusion", "capture", "zml", "rapport"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--hauteur-visible", type=int, required=True)
    args = parser.parse_args()
    levels = ort.GraphOptimizationLevel
    settings = (("stock", None, 4), ("desactive", levels.ORT_DISABLE_ALL, 4),
                ("optimise", levels.ORT_ENABLE_ALL, 4), ("optimise_1_fil", levels.ORT_ENABLE_ALL, 1))
    report = {"ort": ort.__version__, "fichiers": {name: {"path": str(path), "sha256": digest(path)}
              for name, path in (("paire", args.paire), ("fusion", args.fusion), ("capture", args.capture))},
              "sorties_zml": str(args.zml), "sha256_sorties_zml": {
                  path.name: digest(path) for path in sorted(args.zml.glob("0-*.f16"))},
              "hauteur_visible": args.hauteur_visible, "axes": {}}
    with essai_exclusif():
        meta = session(args.paire)
        frames = tensor(args.capture, meta.get_inputs()[0].shape)
        del meta
        report["demi_images_entree"] = deltas(frames[:, :3], frames[:, 3:])
        fuse = session(args.fusion)
        pairs, images = {}, {}
        for tag, level, threads in settings:
            print(f"Paire ORT {tag} ({threads} fils)", flush=True)
            pairs[tag] = cpu_pair(args.paire, frames, level, threads)
            images[tag] = render(fuse, pairs[tag])
        pairs["zml_highest"] = {name: tensor(args.zml / f"0-{name}.f16", ref.shape)
                                for name, ref in pairs["stock"].items()}
        images["zml_highest"] = render(fuse, pairs["zml_highest"])
        for left, right in combinations(pairs, 2):
            report["axes"][f"{left}/{right}"] = {
                "rgb": compare(images[left], images[right], args.hauteur_visible),
                "paire": pair_deltas(pairs[left], pairs[right])}
    args.rapport.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for key, values in report["axes"].items():
        print(key, values["rgb"])


if __name__ == "__main__":
    main()
