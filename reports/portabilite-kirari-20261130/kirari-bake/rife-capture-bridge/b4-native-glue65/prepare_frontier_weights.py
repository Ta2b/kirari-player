#!/usr/bin/env python3
"""Exporte le filtre B4 nœud 65 et vérifie le rangement sur le nœud 66 capturé."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


MODEL_SHA = "50b6112231c6142e985d45a6813efa3600c8018bad7ede0fb7186fa67ecc6810"


def layer(graph, index, input_channels, output_channels):
    conv, act = graph.node[index:index + 2]
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in conv.attribute}
    if (conv.op_type, act.op_type) != ("Conv", "LeakyRelu") or list(act.input) != list(conv.output):
        raise ValueError("frontière Conv/LeakyRelu différente")
    if attrs != {"dilations": [1, 1], "group": 1, "kernel_shape": [3, 3], "pads": [1] * 4, "strides": [2, 2]}:
        raise ValueError("convolution différente")
    initializers = {p.name: p for p in graph.initializer}
    weights, bias = (numpy_helper.to_array(initializers[name]) for name in conv.input[1:])
    if weights.shape != (output_channels, input_channels, 3, 3) or bias.shape != (output_channels,):
        raise ValueError("forme de filtre différente")
    if weights.dtype != np.float16 or bias.dtype != np.float16:
        raise ValueError("paramètres ONNX différents du FP16 archivé")
    alpha, = (onnx.helper.get_attribute_value(a) for a in act.attribute if a.name == "alpha")
    bias = bias.astype("<f4")
    slope = np.full(output_channels, alpha, dtype="<f4")
    padded = np.zeros((output_channels, (input_channels + 15) // 16 * 16, 9), dtype="<f2")
    padded[:, :input_channels] = weights.reshape(output_channels, input_channels, 9)
    bits = padded.view("<u2")
    packed = []
    for tap in range(9):
        for k_base in range(0, padded.shape[1], 16):
            for n_base in range(0, output_channels, 16):
                for lane in range(32):
                    for half_n in range(2):
                        n = n_base + 8 * half_n + lane // 4
                        for half_k in range(2):
                            k = k_base + 8 * half_k + 2 * (lane % 4)
                            packed.append(int(bits[n, k, tap]) | (int(bits[n, k + 1, tap]) << 16))
    return np.asarray(packed, dtype="<u4"), bias, slope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("stride_cuda", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.model.read_bytes()).hexdigest() != MODEL_SHA:
        parser.error("modèle B4 différent de l'archive")
    graph = onnx.load(args.model).graph
    stride_weights, stride_bias, stride_slope = layer(graph, 2, 16, 32)
    if (args.stride_cuda / "cuda_weights.u32").read_bytes() != stride_weights.tobytes():
        parser.error("le rangement du filtre du nœud 66 diffère de CUDA")
    if (args.stride_cuda / "bias.f32").read_bytes() != stride_bias.tobytes() + stride_slope.tobytes():
        parser.error("l'épilogue du nœud 66 diffère de CUDA")
    weights, bias, slope = layer(graph, 0, 28, 16)
    args.out.mkdir()
    for name, array in (("glue65-weights.u32", weights), ("glue65-bias.f32", bias), ("glue65-slope.f32", slope)):
        (args.out / name).write_bytes(array.tobytes())
    print(f"nœud 66 vérifié : {stride_weights.size} mots et {stride_bias.size + stride_slope.size} paramètres exacts")
    print(f"nœud 65 dérivé de l’ONNX authentifié : {weights.size} mots, {bias.size + slope.size} paramètres")


if __name__ == "__main__":
    main()
