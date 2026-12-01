"""Identités et préparation minimale des graphes communs (aucun changement de calcul)."""
import collections
import hashlib
import json
from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GRAPHS = {
    "temporalfix": (
        "reports/tfix-libaji033-20261130/partitions-half-derive/bloc2-batch1.onnx",
        "99aae9393d94449987e71546d24d66c7c0c030e4e060476d0bb80113cad3b601",
    ),
    "span": (
        "build/chantier-nvidia/lot3-span-c64-block4-20261129/cpu/whole.onnx",
        "f6e79e4f83a81b47659924069a16ae8830349667a83b9542e8953921451236d4",
    ),
    "rife": (
        "build/chantier-nvidia/upgrade-11.5-20261130/hardware-certified-isolated/tmp/"
        "kirari-rife-fused-test/rife_v4.25-fusion3-384x640-de0fb71ae50fe082-bloc4.onnx",
        "6118b4fa1897d671cea4f740abbb8347e6b038177149660dfc90b3da0e161a6f",
    ),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor(value):
    t = value.type.tensor_type
    return {"name": value.name, "type": onnx.TensorProto.DataType.Name(t.elem_type),
            "shape": [d.dim_value if d.HasField("dim_value") else d.dim_param or None
                      for d in t.shape.dim] if t.HasField("shape") else None}


def prepare(name, out):
    relative, expected = GRAPHS[name]
    source = ROOT / relative
    if sha(source) != expected:
        raise ValueError(f"SHA-256 différent pour {relative}")
    raw = onnx.load(source, load_external_data=False)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in raw.graph.initializer):
        raise ValueError(f"{relative}: données externes inattendues")
    effective = source
    model = raw
    if name == "rife":
        if any(tensor(v)["shape"] is not None for v in raw.graph.output):
            raise ValueError("La forme de sortie RIFE était supposée absente")
        inferred = onnx.shape_inference.infer_shapes(raw, strict_mode=True, data_prop=True)
        updated = onnx.ModelProto()
        updated.CopyFrom(raw)
        for dst, src in zip(updated.graph.output, inferred.graph.output, strict=True):
            if dst.name != src.name or tensor(src)["shape"] != [1, 52, 192, 320]:
                raise ValueError(f"Contrat de sortie RIFE inattendu : {tensor(src)}")
            dst.type.tensor_type.shape.CopyFrom(src.type.tensor_type.shape)
        without_shape = onnx.ModelProto()
        without_shape.CopyFrom(updated)
        for value in without_shape.graph.output:
            value.type.tensor_type.ClearField("shape")
        if without_shape.SerializeToString() != raw.SerializeToString():
            raise ValueError("Le dérivé RIFE modifie autre chose que la forme de sortie")
        effective = out / "rife-sortie-inferee.onnx"
        onnx.save(updated, effective)
        model = updated
    onnx.checker.check_model(model, full_check=True)
    facts = {"source": relative, "sha256_source": expected,
             "effective": str(effective.relative_to(ROOT)), "sha256_effective": sha(effective),
             "opsets": {op.domain: op.version for op in model.opset_import},
             "operators": dict(sorted(collections.Counter(n.op_type for n in model.graph.node).items())),
             "inputs": [tensor(v) for v in model.graph.input],
             "outputs": [tensor(v) for v in model.graph.output]}
    return effective, facts


if __name__ == "__main__":
    out = HERE / "artifacts"
    out.mkdir(exist_ok=True)
    print(json.dumps({name: prepare(name, out)[1] for name in GRAPHS}, indent=2))
