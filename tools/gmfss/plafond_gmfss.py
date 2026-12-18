#!/usr/bin/env python3
"""Theoretical ceiling of GMFSS's pair and fusion on the RTX 4070 Ti.

Fixes the named dimensions of a graph exported by export_gmfss.py ("H", "W", then "H/2" to "W/8"), infers the
shapes, then counts for each convolution and each matrix product:
- its FLOP (2 per multiply-add, without padding the channels);
- its minimal bytes in f16 (the input read once, the output written once, the weights).

A layer's ceiling is the slower of compute and bytes; a part's (prefix of the node names: feat_ext, metricnet,
flownet for the pair; ifnet, fusionnet for the fusion) is the sum of its layers.

    python3 tools/gmfss/plafond_gmfss.py FUSION.onnx --height 1152 --width 1920 --parts ifnet,fusionnet --layers
    python3 tools/gmfss/plafond_gmfss.py PAIR.onnx --height 1152 --width 1920 --parts feat_ext,metricnet
    python3 tools/gmfss/plafond_gmfss.py PAIR.onnx --height 576 --width 960 --parts flownet

The last line gives GMFlow at half flow for 1152 × 1920 planes: the pair runs it on half its images, which half
flow halves again. Needs onnx and onnxruntime (its symbolic shape inference).
"""
import argparse
import collections

import numpy as np
import onnx

# Throughputs of the RTX 4070 Ti (60 multiprocessors at 2.61 GHz, tensor cores without sparsity) and its
# bandwidth.
PEAK = {"f16": 160.4e12, "f32": 80.2e12, "fp8": 320.8e12}  # f16 sums, f32 sums, FP8 with f16 sums
BANDWIDTH = 504e9


def inferred(path, height, width, *, symbolic=True):
    model = onnx.load(path)
    dims = {"H": height, "W": width}
    for k in (2, 4, 8):
        dims[f"H/{k}"], dims[f"W/{k}"] = height // k, width // k
    for value in list(model.graph.input) + list(model.graph.output):
        for d in value.type.tensor_type.shape.dim:
            if d.dim_param in dims:
                d.dim_value = dims[d.dim_param]
    if not symbolic:
        return onnx.shape_inference.infer_shapes(model)
    from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

    return SymbolicShapeInference.infer_shapes(model, auto_merge=True)


def layers(model, parts):
    """(part, name, FLOP, bytes) of each convolution and matrix product of the requested parts."""
    values = list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in values}
    shapes.update({i.name: list(i.dims) for i in model.graph.initializer})
    rows = []
    for node in model.graph.node:
        part = node.name.strip("/").split("/")[0]
        if part not in parts:
            continue
        if node.op_type == "Conv":
            inp, weight, out = shapes[node.input[0]], shapes[node.input[1]], shapes[node.output[0]]
            flop = 2 * np.prod(out) * weight[1] * np.prod(weight[2:])
            moved = 2 * (np.prod(inp) + np.prod(out) + np.prod(weight))
        elif node.op_type in ("MatMul", "Gemm"):
            a, b, out = shapes[node.input[0]], shapes[node.input[1]], shapes[node.output[0]]
            flop = 2 * np.prod(out) * a[-1]
            moved = 2 * (np.prod(a) + np.prod(b) + np.prod(out))
        else:
            continue
        rows.append((part, node.name, float(flop), float(moved)))
    return rows


def ceiling(flop, moved, sums):
    return max(flop / PEAK[sums], moved / BANDWIDTH)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="graphe d'export_gmfss.py (la paire ou la fusion)")
    parser.add_argument("--height", type=int, required=True, help="H : hauteur des plans remplis")
    parser.add_argument("--width", type=int, required=True, help="W : largeur des plans remplis")
    parser.add_argument("--parts", required=True, help="préfixes des morceaux, séparés par des virgules")
    parser.add_argument("--layers", action="store_true", help="une ligne par couche en plus")
    args = parser.parse_args()
    rows = layers(inferred(args.model, args.height, args.width), set(args.parts.split(",")))
    totals = collections.defaultdict(lambda: np.zeros(6))
    for part, _, flop, moved in rows:
        t = totals[part]
        t += (flop, moved, ceiling(flop, moved, "f16"), ceiling(flop, moved, "f32"), ceiling(flop, moved, "fp8"), 1)
    print(f"{args.model} à {args.height} × {args.width}")
    for part, (flop, moved, f16, f32, fp8, count) in totals.items():
        print(f"  {part:10s} {int(count):4d} couches {flop / 1e9:8.1f} Gflop {moved / 1e6:8.0f} Mo  plafond f16 "
              f"{f16 * 1e3:6.2f} ms, f32 {f32 * 1e3:6.2f} ms, FP8 {fp8 * 1e3:6.2f} ms  (calcul f16 seul "
              f"{flop / PEAK['f16'] * 1e3:.2f} ms, octets seuls {moved / BANDWIDTH * 1e3:.2f} ms)")
    if args.layers:
        for part, name, flop, moved in rows:
            bound = "calcul" if flop / PEAK["f16"] >= moved / BANDWIDTH else "octets"
            print(f"    {name:75s} {flop / 1e9:7.1f} Gflop {moved / 1e6:7.1f} Mo  "
                  f"f16 {ceiling(flop, moved, 'f16') * 1e3:5.2f} ms ({bound})")


if __name__ == "__main__":
    main()
