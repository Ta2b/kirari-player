#!/usr/bin/env python3
"""Témoin GMFSS fusion : valeurs de poids inchangées, calcul FP32, externes FP16."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[3]
MODEL = Path("/tmp/kirari-gmfss-conv-cache-final-20261129/profil/.cache/kirari/modeles/"
             "gmfss_fortuna_union_fusion-1920x1152-t2-8b50ad681f7c32ec.onnx")
FIXTURE = Path("/tmp/kirari-gmfss-reuse-abba.KKBK3Q")
SHA = {
    "model": "76b14e6b8fc49cc12b914f82bc8accfbc5ff0abc684b902ec056e762c1320f9e",
    "oracle.json": "40020180e00a5c93aa4bf31fcfe007a08a84b5293c780d63d67ac34334e45de6",
    "out.f32": "69742bfc1a3486dde0944d896c6c672a59000927f42f34f24b84c305132332ca",
    "out-trt113.f16": "1e7db161aaa5bc7a3ff985a80fc95d35ad5833016193674d1f778f712387e7f6",
    "out-rounded-fp32.f16": "6bfcc76f19efbe9bc048a8c5fc337685ba92530585a5f04ac0a3d1db3d3abc7c",
}
INPUTS = {"half0": (1, 3, 576, 960), "half1": (1, 3, 576, 960), "time": (1, 1, 1, 1)}
for side in (0, 1):
    for level, shape in enumerate(((67, 576, 960), (128, 288, 480), (192, 144, 240)), 1):
        INPUTS[f"warped{side}_{level}"] = (1, *shape)
OUTPUTS = {"out": (1, 3, 1152, 1920)}
F16, F32 = TensorProto.FLOAT16, TensorProto.FLOAT
PREFIX = "kirari_reference_fp32__"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def authenticate(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    require(actual == expected, f"SHA-256 inattendu : {path}")
    return actual


def contract(values, shapes):
    actual = {v.name: (v.type.tensor_type.elem_type,
                       tuple(d.dim_value for d in v.type.tensor_type.shape.dim)) for v in values}
    require(len(values) == len(actual) and actual == {k: (F16, s) for k, s in shapes.items()},
            f"contrat FP16 inattendu : {actual}")


def tensors(g):
    yield from g.initializer
    for node in g.node:
        require(not node.domain, f"domaine inattendu : {node.domain}")
        for attr in node.attribute:
            require(attr.type not in (AttributeProto.GRAPH, AttributeProto.GRAPHS,
                                      AttributeProto.SPARSE_TENSOR, AttributeProto.SPARSE_TENSORS,
                                      AttributeProto.TYPE_PROTO, AttributeProto.TYPE_PROTOS),
                    f"attribut incompatible : {node.name}/{attr.name}")
            if attr.type == AttributeProto.TENSOR:
                yield attr.t
            elif attr.type == AttributeProto.TENSORS:
                yield from attr.tensors


def check_promoted_tensors(source, promoted):
    counts = Counter()
    for before, after in zip(tensors(source), tensors(promoted), strict=True):
        require(before.data_location != TensorProto.EXTERNAL and not before.external_data,
                f"stockage externe inattendu : {before.name}")
        if before.data_type == F16:
            a, b = numpy_helper.to_array(before), numpy_helper.to_array(after)
            require(after.data_type == F32 and a.shape == b.shape and before.name == after.name,
                    f"poids mal promu : {before.name}")
            # Comparaison binaire en FP32, y compris signe de zéro ; détection d'un delta
            # inférieur au quantum FP16 qui disparaîtrait dans un aller-retour FP16.
            expected = a.astype(np.float32)
            require(np.isfinite(expected).all() and np.array_equal(expected.view("u4"), b.view("u4")),
                    f"valeur FP32 différente ou non finie : {before.name}")
            counts["fp16_promoted"] += 1
            counts["fp16_values"] += a.size
        else:
            require(before == after, f"tenseur non FP16 altéré : {before.name}")
            counts["other_unchanged"] += 1
    return dict(counts)


def rename_node_values(node, replacements):
    for names in (node.input, node.output):
        for i, name in enumerate(names):
            names[i] = replacements.get(name, name)


def wrap(model, promote):
    source = model.graph
    require(not source.value_info and not source.sparse_initializer and not model.functions,
            "métadonnées intermédiaires ou sous-graphes inattendus")
    require([(o.domain, o.version) for o in model.opset_import] == [("", 17)], "opset inattendu")
    contract(source.input, INPUTS)
    contract(source.output, OUTPUTS)
    names = {v.name for v in list(source.input) + list(source.output) + list(source.initializer)}
    names |= {n.name for n in source.node} | {s for n in source.node for s in (*n.input, *n.output)}
    require(not any(n.startswith(PREFIX) for n in names), "collision de nom")

    ref = promote(model)
    tensor_checks = check_promoted_tensors(source, ref.graph)
    wrapped = onnx.ModelProto()
    wrapped.CopyFrom(ref)
    g = wrapped.graph
    body = list(g.node)
    inner = {name: PREFIX + name for name in (*INPUTS, *OUTPUTS)}
    for node in body:
        rename_node_values(node, inner)
    g.ClearField("node")
    g.node.extend(helper.make_node("Cast", [v.name], [inner[v.name]], to=F32, name=PREFIX + "in_" + v.name)
                  for v in source.input)
    g.node.extend(body)
    g.node.extend(helper.make_node("Cast", [inner[v.name]], [v.name], to=F16, name=PREFIX + "out_" + v.name)
                  for v in source.output)
    g.ClearField("input")
    g.input.extend(source.input)
    g.ClearField("output")
    g.output.extend(source.output)
    contract(g.input, INPUTS)
    contract(g.output, OUTPUTS)
    # Unwrap: hormis les Cast de bord et le renommage, le corps doit être
    # exactement celui du promoteur utilisé par l'oracle.
    back = {v: k for k, v in inner.items()}
    for check, original in zip(g.node[len(INPUTS):-len(OUTPUTS)], ref.graph.node, strict=True):
        clone = onnx.NodeProto()
        clone.CopyFrom(check)
        rename_node_values(clone, back)
        require(clone == original, f"nœud intermédiaire altéré : {original.name}")
    require(ref.graph.initializer == g.initializer, "initialiseurs du témoin altérés")
    onnx.checker.check_model(wrapped)
    inferred = onnx.shape_inference.infer_shapes(wrapped, check_type=True, strict_mode=True)
    inferred_g = inferred.graph
    intermediate = {v.name: v.type.tensor_type.elem_type for v in inferred_g.value_info}
    require(not any(t == F16 for t in intermediate.values()), "FP16 interne inattendu")
    for n in g.node[len(INPUTS):-len(OUTPUTS)]:
        require(all(not name or intermediate.get(name, 0) != 0 for name in n.output),
                f"type interne non inféré : {n.name}")
    require(all(intermediate.get(i) == F32 for i in inner.values()), "frontière FP32 non inférée")
    return wrapped, tensor_checks, Counter(TensorProto.DataType.Name(t) for t in intermediate.values())


def fixtures(path):
    oracle = path / "oracle"
    for name, sha in SHA.items():
        if name != "model":
            authenticate(oracle / name, sha)
    manifest = json.loads((oracle / "oracle.json").read_text())
    require(manifest["model_sha256"] == SHA["model"], "oracle pour un autre modèle")
    require({k: tuple(v["shape"]) for k, v in manifest["inputs"].items()} == INPUTS, "entrées de l’oracle")
    require(manifest["output"]["sha256"] == SHA["out.f32"], "sortie de l’oracle")
    for name, value in manifest["inputs"].items():
        raw = path / "fusion-inputs" / (name + ".f16")
        require(raw.stat().st_size == 2 * math.prod(INPUTS[name]), f"longueur {name}")
        authenticate(raw, value["sha256"])
    require((path / "fusion-inputs/time.f16").read_bytes() == b"\x00\x38", "instant autre que 0,5")
    exact = np.fromfile(oracle / "out.f32", dtype="<f4")
    rounded = np.fromfile(oracle / "out-rounded-fp32.f16", dtype="<f2")
    require(exact.size == math.prod(OUTPUTS["out"]) and np.isfinite(exact).all(), "oracle inexploitable")
    require(np.array_equal(exact.astype("<f2").view("<u2"), rounded.view("<u2")), "oracle arrondi différent")
    return {
        "manifest_sha256": SHA["oracle.json"],
        "input_bytes": 2 * sum(map(math.prod, INPUTS.values())),
        "cpu_oracle_rounded_bit_exact": True,
        "cpu_oracle_rounded_psnr_db": [
            float(-10 * np.log10(np.mean(d * d, dtype=np.float64)))
            for d in (exact - rounded).reshape(3, -1)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--onnx-out", type=Path, help="Générer le fichier local, sans écraser (≈53 Mo).")
    args = parser.parse_args()
    authenticate(args.model, SHA["model"])
    values = fixtures(args.fixture)
    sys.path.insert(0, str(ROOT / "tools/bench/qualite"))
    from fp32 import promote

    source = onnx.load(args.model, load_external_data=False)
    wrapped, tensor_checks, types = wrap(source, promote)
    encoded = wrapped.SerializeToString(deterministic=True)
    if args.onnx_out:
        with args.onnx_out.open("xb") as stream:
            stream.write(encoded)
    print(json.dumps({
        "onnx": onnx.__version__,
        "source_sha256": SHA["model"],
        "derived_sha256": hashlib.sha256(encoded).hexdigest(),
        "derived_bytes": len(encoded),
        "saved": args.onnx_out is not None,
        "original_operators": dict(Counter(n.op_type for n in source.graph.node)),
        "extra_casts_to_fp32": len(INPUTS),
        "extra_casts_to_fp16": len(OUTPUTS),
        "internal_inferred_types": types,
        "verified_tensor_values": tensor_checks,
        **values,
    }, indent=2))


if __name__ == "__main__":
    main()
