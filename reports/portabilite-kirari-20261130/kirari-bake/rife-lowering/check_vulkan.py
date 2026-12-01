#!/usr/bin/env python3
"""Vérifie une exécution NCNN Vulkan complète contre l'ONNX RIFE d'origine promu en FP32."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnxruntime as ort

from check_cpu import digest, load_case, metrics, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("lifted", "param", "weights", "runner", "shader"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--grids", choices=(8, 10), type=int, required=True)
    parser.add_argument("--shape", nargs=2, type=int, required=True, metavar=("H", "W"))
    parser.add_argument("--nia", type=Path)
    parser.add_argument("--direct-convolution", action="store_true")
    args = parser.parse_args()
    height, width = args.shape
    inputs, case = load_case(height, width, args.nia)
    ref = predict(args.lifted, inputs)
    with tempfile.TemporaryDirectory(prefix="rife-slang-vulkan-") as directory:
        raw = Path(directory) / "input.f32"
        out = Path(directory) / "output.f32"
        inputs.astype("<f4", copy=False).tofile(raw)
        options = ["--direct-convolution"] if args.direct_convolution else []
        run = subprocess.run(
            [args.runner, str(args.gpu), str(height), str(width), str(args.grids),
             args.param, args.weights, args.shader, raw, out, *options],
            stdout=subprocess.PIPE, text=True, check=True, timeout=100,
        )
        receipt = json.loads(run.stdout)
        if (receipt["slang_grid_dispatches"] != args.grids or
                receipt["chain_submissions"] != 1 or receipt["output_readbacks"] != 1 or
                receipt["direct_convolution"] != args.direct_convolution):
            raise ValueError("Le rejeu Vulkan ne suit pas le contrat de qualification")
        actual = np.fromfile(out, dtype="<f4").reshape(ref.shape)
        receipt["output_sha256"] = digest(out)
    compare = metrics(ref, actual)
    print(json.dumps({
        "case": case,
        "oracle": {"runtime": ort.__version__, "provider": "CPUExecutionProvider"},
        "sha256": {key: digest(getattr(args, key)) for key in ("lifted", "param", "weights", "runner", "shader")},
        "vulkan": receipt,
        "parity": compare,
    }, indent=2, allow_nan=False))
    return int(not compare["valid"] or compare["beyond_atol_rtol_1e-4"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
