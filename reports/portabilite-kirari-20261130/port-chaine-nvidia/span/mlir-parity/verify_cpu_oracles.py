#!/usr/bin/env python3
"""Recoupe l'oracle des tuiles avec le vrai opérateur ONNX Runtime CPU FP32."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, numpy_helper

from parity import (JOBS, MLIR, ROUTES, input_value, invocations, load_weights,
                    need, reference_tile, selected_tiles, sha, smoke_cases)


def reference_ort(job, cfg, salt):
    model = onnx.load(job["path"])
    graph = model.graph
    for tensor in graph.initializer:
        weight = numpy_helper.to_array(tensor).astype(np.float32)
        tensor.CopyFrom(numpy_helper.from_array(weight, tensor.name))
    graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT
    graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    need(session.get_providers() == ["CPUExecutionProvider"], "oracle ORT CPU attendu")
    size = math.prod(cfg["shape"])
    need(size <= 16_777_216 and math.prod(cfg["output_shape"]) <= 16_777_216, "oracle dense hors budget")
    x = input_value(np.arange(size, dtype=np.uint32), salt).astype(np.float32).reshape(cfg["shape"])
    raw = session.run(None, {graph.input[0].name: x})[0]
    need(list(raw.shape) == cfg["output_shape"] and np.isfinite(raw).all(), "sortie ORT incohérente")
    return raw.astype(np.float16).astype(np.float32).ravel() if cfg["output_round_half"] else raw.ravel()


def run(output):
    jobs = json.loads(JOBS.read_text())["pieces"]
    route_doc = json.loads(ROUTES.read_text())
    mlir = json.loads(MLIR.read_text())
    need(mlir["source"] == sha(ROUTES) and mlir["jobs"] == sha(JOBS), "sources des reçus incohérentes")
    report = []
    for name in smoke_cases(jobs, route_doc["routes"], mlir):
        cfg = route_doc["routes"][name]
        dims, _, _, _, grid = invocations(cfg)
        salt = int(mlir["routes"][name]["module"][:8], 16)
        weights, bias = load_weights(jobs[name], cfg)
        measured = reference_ort(jobs[name], cfg, salt)
        results = [sample for tile in selected_tiles(dims, grid)
                   for sample in reference_tile(tile, dims, weights, bias, salt)]
        outside = [(i, f, lo, hi, float(measured[i])) for i, f, lo, hi in results if not lo <= measured[i] <= hi]
        need(not outside, f"oracle ORT hors enveloppe {name} : {outside[:2]}")
        report.append({"case": name, "samples": len(results), "outside": len(outside),
                       "max_abs_vs_cpu_ort_fp32": max(abs(value - float(measured[i])) for i, value, _, _ in results)})
    output.write_text(json.dumps({"ort": ort.__version__, "cpu_only": True, "cases": report}, indent=2) + "\n")
    print(json.dumps({"cases": len(report), "samples": sum(r["samples"] for r in report), "outside": 0}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
