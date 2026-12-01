#!/usr/bin/env python3
"""Vérifie l'activation réelle du corps B4 contre ONNX Runtime CPU FP32."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort

from split import MODEL_SHA, ONNX_TAIL_NAME, require, sha


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/bench/qualite"))
from fp32 import promote


X4_SHA = "52f32f28b23f549bbae9bfe0d945c5338060663133e2535d97d9055537ed1fc2"
X4_SHAPE = (1, 28, 1088, 1920)
BODY_SHAPE = (1, 32, 272, 480)
ATOL = RTOL = 1e-4


def graph_before_tail(path):
    require(sha(path) == MODEL_SHA, "Partition originale ONNX B4 différente")
    model = promote(onnx.load(path))
    graph = model.graph
    head = graph.node[-1]
    require(head.name == ONNX_TAIL_NAME and head.op_type == "ConvTranspose"
            and len(head.input) == 3 and len(graph.output) == 1
            and head.output[0] == graph.output[0].name, "Transposée terminale inattendue")
    name = head.input[0]
    head_parameters = set(head.input[1:])
    del graph.node[-1]
    del graph.output[:]
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name in head_parameters:
            del graph.initializer[i]
    graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, BODY_SHAPE))
    onnx.checker.check_model(model)
    return model, name


def compare(model_path, input_path, ncnn_path):
    require(sha(input_path) == X4_SHA, "Trace GPU X4 inattendue")
    model, name = graph_before_tail(model_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.enable_mem_pattern = False
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    arg, = session.get_inputs()
    require(session.get_providers() == ["CPUExecutionProvider"] and tuple(arg.shape) == X4_SHAPE
            and arg.type == "tensor(float)", "Contrat ou exécuteur de l'oracle invalide")
    fixture = np.memmap(input_path, dtype="<f4", mode="r", shape=X4_SHAPE)
    reference, = session.run([name], {arg.name: fixture})
    ncnn = np.fromfile(ncnn_path, dtype="<f4").reshape(BODY_SHAPE)
    require(np.isfinite(reference).all() and np.isfinite(ncnn).all() and reference.shape == BODY_SHAPE,
            "Sortie B4 invalide")
    residual = np.abs(ncnn - reference)
    differences = int(np.count_nonzero(~np.isclose(ncnn, reference, rtol=RTOL, atol=ATOL)))
    result = {
        "provider": "CPUExecutionProvider", "onnxruntime": ort.__version__,
        "ncnn_input_sha256": X4_SHA, "ncnn_output_sha256": sha(ncnn_path), "model_sha256": MODEL_SHA,
        "onnx_cut_blob": name, "shape": list(BODY_SHAPE), "dtype": "float32", "count": ncnn.size,
        "max_abs": float(residual.max()), "mean_abs": float(residual.mean(dtype=np.float64)),
        "p99_abs": float(np.quantile(residual, 0.99)), "atol": ATOL, "rtol": RTOL,
        "outside_tolerance": differences, "passed": differences == 0,
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("x4", type=Path)
    parser.add_argument("ncnn_output", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    outcome = compare(args.onnx, args.x4, args.ncnn_output)
    args.out.write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: outcome[k] for k in ("count", "max_abs", "p99_abs", "outside_tolerance")}))
    raise SystemExit(0 if outcome["passed"] else 1)
