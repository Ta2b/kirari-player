#!/usr/bin/env python3
"""Mesure la première convolution du SPAN Performance FP16 en direct et en Winograd vertical.

Copier span_f4_c48/{BUILD.bazel,main.zig} et src/gpu/zml/sdk/trace.zig dans
un paquet du SDK épinglé, puis construire sa cible :span_f4_c48 en release.
Le banc résident est la cible :span_layer de couche_span.py.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import numpy_helper

from couche_span import cuda_environment, digest, quality, records
from origine import audit
from serie import essai_exclusif
from span_fp8_c1 import activation_c1

SHAPE = [1, 540, 960, 48]
VARIANTS = ["direct", "vertical4"]


def prepare(model_path, capture, out):
    model = onnx.load(model_path)
    node, = [n for n in model.graph.node if n.name == "/block_1/c1_r/eval_conv/Conv" and n.op_type == "Conv"]
    tensors = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer if t.name in node.input[1:]}
    weight, bias = (tensors[name] for name in node.input[1:])
    if weight.shape != (48, 48, 3, 3) or bias.shape != (48,) or weight.dtype != np.float16:
        raise ValueError("C1 du SPAN Performance FP16 attendue")
    with (out / "poids.bin").open("xb") as weights:
        weights.write(weight.transpose(0, 2, 3, 1).astype("<f2").tobytes())
        weights.write(bias.astype("<f4").tobytes())
    activation_c1(model, node, capture).transpose(0, 2, 3, 1).astype("<f2").tofile(out / "activation.f16")
    case = {"variants": VARIANTS, "inputs": [{"shape": SHAPE, "file": "activation.f16"}], "output": SHAPE}
    (out / "case.json").write_text(json.dumps(case, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("onnx", "capture", "frontal", "banc", "plugin", "sortie"):
        parser.add_argument("--" + key, required=True, type=lambda s: Path(s).absolute())
    parser.add_argument("--passes", type=int, default=80)
    parser.add_argument("--chauffe", type=int, default=15)
    args = parser.parse_args()
    if args.passes < 2 or args.chauffe < 1:
        parser.error("deux passes et une chauffe au minimum")
    out = args.sortie
    out.mkdir(parents=True, exist_ok=False)
    with essai_exclusif():
        prepare(args.onnx, args.capture, out)
    subprocess.run([args.frontal, out / "poids.bin", out], check=True)
    env = cuda_environment(args.plugin)
    log = out / "pjrt.tsv"
    with essai_exclusif(), log.open("w") as stream:
        subprocess.run([args.banc, "measure-fragment", args.plugin, out, str(args.passes), str(args.chauffe)],
                       env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    report = {"shape": SHAPE, "points": [0, 0.75, -0.75, 1.5, -1.5, "inf"], "band_rows": 36,
              "sha256": {str(p): digest(p) for p in (args.onnx, args.capture, args.frontal, args.banc,
                                                      args.plugin, out / "activation.f16")},
              "XLA_FLAGS": env["XLA_FLAGS"], "rounds": [], "memory_bytes": {}, "hlo": {}}
    records(args, log.read_text(errors="replace"), report, VARIANTS)
    for name in VARIANTS:
        binary, = out.glob(f"{name}.mlir.*.0.pjrt")
        report["hlo"][name] = audit(out / (name + ".mlir"), binary, out)
        if report["hlo"][name]["stablehlo_custom_calls"]:
            raise ValueError("appel externe explicite dans le graphe du frontal")
    report["quality"] = quality(out, candidate="vertical4", channels=48)
    report["seams"] = quality(out, candidate="vertical4", seams=36, channels=48)
    (out / "rapport.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(report["rounds"], report["quality"])


if __name__ == "__main__":
    main()
