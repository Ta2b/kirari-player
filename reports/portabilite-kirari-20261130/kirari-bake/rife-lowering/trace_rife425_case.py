#!/usr/bin/env python3
"""Repère le premier warp divergent dans le stress RIFE 4.25, 64×96 et t=0,25."""

import argparse
import json
from pathlib import Path
import tempfile
import sys
import subprocess
import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/bench/qualite"))
from modeles import rife_input



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lowered", type=Path)
    parser.add_argument("ncnn_program", type=Path)
    parser.add_argument("ncnn_param", type=Path)
    parser.add_argument("ncnn_weights", type=Path)
    args = parser.parse_args()
    height, width = 64, 96
    rng = np.random.default_rng(20261201)
    a, b = [rng.random((3, height, width), dtype=np.float32) for _ in range(2)]
    inputs = rife_input(a, b, 0.25, 11)
    model = onnx.load(args.lowered)
    producers = {out: node for node in model.graph.node for out in node.output}
    warps = [
        (node.name, (node.input[0], producers[node.input[1]].input[0], node.output[0]))
        for node in model.graph.node if node.op_type == "GridSample"
    ]
    outputs = list(dict.fromkeys(out for _, names in warps for out in names))
    for out in outputs:
        model.graph.output.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, [None] * 4))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), options,
                                   providers=["CPUExecutionProvider"])
    reference = dict(zip(outputs, session.run(outputs, {"input": inputs}), strict=True))
    layers = [
        line.split() for line in args.ncnn_param.read_text().splitlines()
        if line.startswith("GridSample ")
    ]
    if len(warps) != 10 or len(layers) != len(warps):
        raise ValueError("Nombre de warps RIFE 4.25 inattendu")
    results = []
    with tempfile.TemporaryDirectory(prefix="rife-lowering-trace-") as workdir:
        raw = Path(workdir) / "input.f32"
        output = Path(workdir) / "output.f32"
        inputs.tofile(raw)
        for index, ((name, onnx_names), layer) in enumerate(zip(warps, layers, strict=True)):
            if layer[1] != f"permutegridsample_{index}" or set(layer[7:]) != {
                "0=1", "1=2", "2=1", "3=1"
            }:
                raise ValueError(f"Paramètres NCNN du warp {index} inattendus")
            for kind, onnx_name, blob in zip(
                ("source", "grid", "warp"), onnx_names, layer[4:7], strict=True
            ):
                ref = reference[onnx_name]
                subprocess.run(
                    [args.ncnn_program, args.ncnn_param, args.ncnn_weights, str(height),
                     str(width), raw, output, blob, str(ref.shape[1])], check=True,
                )
                actual = np.fromfile(output, dtype=np.float32).reshape(ref.shape)
                error = np.abs(ref.astype(np.float64) - actual)
                results.append({
                    "onnx_node": name,
                    "ncnn_layer": layer[1],
                    "ncnn_blob": blob,
                    "kind": kind,
                    "max_abs": float(error.max()),
                    "rmse": float(np.sqrt(np.mean(error**2))),
                    "beyond_atol_rtol_1e-4":
                        int(np.count_nonzero(error > (1e-4 + 1e-4 * np.abs(ref)))),
                })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
