"""Inventorie les convolutions ONNX, sans confondre nœud, tactique et coût mesuré."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import onnx


WEIGHT_INDEX = {"Conv": 1, "ConvTranspose": 1, "ConvInteger": 1, "QLinearConv": 3}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tensor_shapes(graph):
    result = {}
    for value in (*graph.input, *graph.value_info, *graph.output):
        tensor = value.type.tensor_type
        if tensor.HasField("shape"):
            result[value.name] = [d.dim_value if d.HasField("dim_value") else d.dim_param or None
                                  for d in tensor.shape.dim]
    return result


def nodes(graph, path="g", outer=None):
    local = {**(outer or {}), **{w.name: list(w.dims) for w in graph.initializer}}
    dims = tensor_shapes(graph)
    for ordinal, node in enumerate(graph.node):
        here = f"{path}/{ordinal}"
        attrs = {a.name: a for a in node.attribute}
        if node.op_type == "Constant" and node.domain in ("", "ai.onnx") and node.output:
            value = attrs.get("value")
            if value is not None and value.type == onnx.AttributeProto.TENSOR:
                if value.t.data_location == onnx.TensorProto.EXTERNAL:
                    raise ValueError(f"constante externe non attestée : {here}")
                local[node.output[0]] = list(value.t.dims)
        if node.domain in ("", "ai.onnx") and node.op_type in WEIGHT_INDEX:
            weight_ix = WEIGHT_INDEX[node.op_type]
            weight = node.input[weight_ix] if len(node.input) > weight_ix else None
            w = local.get(weight)
            if w is None:
                inferred = dims.get(weight)
                if inferred and all(isinstance(d, int) and d > 0 for d in inferred):
                    w = inferred
            group = attrs["group"].i if "group" in attrs else 1
            if w and len(w) >= 3:
                cin, cout = (w[0], w[1] * group) if node.op_type == "ConvTranspose" else (w[1] * group, w[0])
                kernel = w[2:]
            else:
                cin = cout = None
                kernel = list(attrs["kernel_shape"].ints) if "kernel_shape" in attrs else None
            scope = node.name.strip("/").split("/", 1)[0] or "(sans nom)"
            yield {"id": here, "name": node.name or None, "scope": scope, "op": node.op_type, "weight": weight,
                   "weight_shape": w, "channels_in": cin, "channels_out": cout, "kernel": kernel,
                   "groups": group, "strides": list(attrs["strides"].ints) if "strides" in attrs else None,
                   "dilations": list(attrs["dilations"].ints) if "dilations" in attrs else None,
                   "input_shape": dims.get(node.input[0]), "output_shape": dims.get(node.output[0])}
        for name, a in attrs.items():
            if a.type == onnx.AttributeProto.GRAPH:
                yield from nodes(a.g, f"{here}:{name}", local)
            elif a.type == onnx.AttributeProto.GRAPHS:
                for i, child in enumerate(a.graphs):
                    yield from nodes(child, f"{here}:{name}/{i}", local)


def inventory(proof, expected_sha):
    if sha(proof) != expected_sha:
        raise ValueError("identité du manifeste de modèles différente")
    record = json.loads(proof.read_text(encoding="utf-8"))
    stage = proof.parent / "stage"
    if Path(record["stage"]) != stage:
        raise ValueError("le manifeste ne décrit pas ce stage")
    result = {"proof_sha256": expected_sha, "version_onnx": onnx.__version__,
              "scope": "Nœuds ONNX des modèles du stage ; aucun temps par noyau déduit", "models": {}}
    for relative, wanted in sorted(record["models"].items()):
        name = Path(relative)
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"chemin de modèle invalide : {relative}")
        file = stage / "models" / name
        if sha(file) != wanted:
            raise ValueError(f"poids non authentifiés : {relative}")
        source = onnx.load_model(file, load_external_data=False)
        if any(w.data_location == onnx.TensorProto.EXTERNAL for w in source.graph.initializer):
            raise ValueError(f"poids externes non attestés : {relative}")
        try:
            graph = onnx.shape_inference.infer_shapes(source).graph
            inferred = True
        except (onnx.shape_inference.InferenceError, RuntimeError):
            graph, inferred = source.graph, False
        convolutions = list(nodes(graph))
        result["models"][relative] = {"sha256": wanted, "shape_inference_completed": inferred,
                                      "counts": dict(Counter(n["op"] for n in convolutions)),
                                      "scopes": dict(Counter(n["scope"] for n in convolutions)),
                                      "convolutions": convolutions}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("proof", type=Path)
    cli.add_argument("expected_sha")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = inventory(args.proof.resolve(), args.expected_sha)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")
    print(json.dumps({"models": len(result["models"]),
                      "convolutions": sum(len(m["convolutions"]) for m in result["models"].values())}))
