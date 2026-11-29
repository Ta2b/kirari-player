#!/usr/bin/env python3
"""Compare deux formulations ZML de la remontée C128→C64 dans un raccord de GridNet Union.

Le fragment comprend les branches montante et résiduelle jusqu'à leur addition. Les poids
viennent de l'ONNX FP16 de fusion spécialisé par le lecteur. Les entrées viennent soit des
cartes NHWC du banc natif (vérification de ses poids), soit d'une paire de captures NCHW
dans un .npz, avec les noms exacts des tenseurs de l'ONNX. Seule la transposée change.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
import onnx

from couche_span import digest
from d2_rife import measure, read_case
from serie import essai_exclusif


def require(condition, message):
    if not condition:
        raise ValueError(message)


def gridnet(model, block):
    graph = model.graph
    inputs = {v.name: v.type.tensor_type for v in graph.input}
    names = ["half0", "half1", "time"] + [f"warped{s}_{d}" for s in (0, 1) for d in (1, 2, 3)]
    require(list(inputs) == names and [v.name for v in graph.output] == ["out"] and
            any(n.op_type == "GridSample" for n in graph.node), "fusion Union complète attendue")
    shapes = {k: [d.dim_value for d in v.shape.dim] for k, v in inputs.items()}
    require(len(shapes["half0"]) == 4, "image half0 NCHW attendue")
    h, w = shapes["half0"][2:]
    expect = [[1, 3, h, w]] * 2 + [[1, 1, 1, 1]]
    expect += [[1, 67, h, w], [1, 128, h // 2, w // 2], [1, 192, h // 4, w // 4]] * 2
    require(h > 0 and w > 0 and h % 4 == w % 4 == 0 and list(shapes.values()) == expect and
            all(v.elem_type == onnx.TensorProto.FLOAT16 for v in inputs.values()),
            "ONNX de lecture FP16 spécialisé aux dimensions réelles attendu")
    by_name = {n.name: n for n in graph.node}
    writer = {o: n for n in graph.node for o in n.output}
    params = {t.name: t for t in graph.initializer}
    layers, cuts, slopes = {}, [], []
    for path, label in (("residual", "res"), ("upsample", "up")):
        name = f"{path}_model_{block}"
        prefix = f"/fusionnet/{name}/{name}."
        for stage in (0, 2):
            sub = by_name[prefix + f"{stage}/Sub"]
            positive, scale = (writer[i] for i in sub.input)
            negative = writer[next(i for i in scale.input if i not in params)]
            neg = writer[negative.input[0]]
            require((sub.op_type, positive.op_type, scale.op_type, negative.op_type, neg.op_type) ==
                    ("Sub", "Relu", "Mul", "Relu", "Neg") and list(positive.input) == list(neg.input),
                    f"PReLU ONNX inattendu dans {prefix}{stage}")
            slope, = [i for i in scale.input if i in params]
            slopes.append(slope)
            if stage == 0:
                cuts.append(positive.input[0])
            conv = "ConvTranspose" if path == "upsample" and stage == 0 else "Conv"
            n = by_name[prefix + f"{stage + 1}/{conv}"]
            require(n.op_type == conv and n.input[0] == sub.output[0] and len(n.input) == 3,
                    f"raccord PReLU→{conv} inattendu")
            if stage == 2:
                require(positive.input[0] == layers[(label, 1)].output[0], "seconde activation déconnectée")
            layers[(label, stage + 1)] = n
    residual = layers["res", 3].output[0]
    addition, = [n for n in graph.node if n.op_type == "Add" and set(n.input) == {residual, cuts[0]}]
    end, = [n for n in graph.node if n.op_type == "Add" and
            set(n.input) == {layers["up", 3].output[0], addition.output[0]}]
    result = end.output[0]

    needed = set()

    def visit(k):
        if k in cuts or k in params:
            return
        n = writer[k]
        if n.name in needed:
            return
        needed.add(n.name)
        for arg in n.input:
            visit(arg)

    visit(result)
    nodes = [n for n in graph.node if n.name in needed]
    require(Counter(n.op_type for n in nodes) == {
        "Relu": 8, "Neg": 4, "Mul": 4, "Sub": 4, "Conv": 3, "ConvTranspose": 1, "Add": 2
    }, "les deux branches ne forment pas le raccord GridNet attendu")
    return nodes, params, cuts, [[1, 64, h, w], [1, 128, h // 2, w // 2]], result, layers, slopes


def manifest(nodes, params, cuts, shapes, result, phases=False, convolution=None):
    tensors, ids, operations = [], {}, []
    blob = bytearray()

    def allocate(name, shape):
        require(name not in ids, f"tenseur redéfini : {name}")
        ids[name] = len(tensors)
        tensors.append({"dtype": "f16", "dims": list(shape)})
        return ids[name]

    def operand(name):
        if name not in ids:
            a = onnx.numpy_helper.to_array(params[name])
            require(a.dtype == np.float16, f"paramètre FP16 attendu : {name}")
            data = a.astype("<f2", copy=False).tobytes()
            index = allocate(name, a.shape)
            tensors[index].update(offset=len(blob), size=len(data))
            blob.extend(data)
        return ids[name]

    for cut, shape in zip(cuts, shapes, strict=True):
        allocate(cut, shape)
    for n in nodes:
        args = [operand(name) for name in n.input]
        dims = [tensors[j]["dims"] for j in args]
        integers = []
        if n.op_type == "Conv" and convolution is not None:
            integers, shape = convolution(n, dims)
        elif n.op_type in ("ConvTranspose", "Conv"):
            up = n.op_type == "ConvTranspose"
            stride, kernel = (2, 4) if up else (1, 3)
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            require(attrs == {"dilations": [1, 1], "group": 1, "kernel_shape": [kernel] * 2,
                              "pads": [1] * 4, "strides": [stride] * 2} and
                    dims[1:] == [[128, 64, 4, 4] if up else [64, 64, 3, 3], [64]] and
                    dims[0] == shapes[int(up)], f"convolution non reconnue : {n.name}")
            integers = [stride, stride, 1, 1, 1, 1, 1, 1, 0, 0, 1, int(up and phases)]
            shape = shapes[0]
        else:
            require(not n.attribute and n.op_type in ("Add", "Relu", "Neg", "Mul", "Sub"),
                    f"opérateur inattendu : {n.name}")
            shape = np.broadcast_shapes(*dims)
        name, = n.output
        output = allocate(name, shape)
        operations.append({"op": n.op_type, "name": n.name, "ins": args, "outs": [output], "i": integers})
    program = {"family": "motion", "io": "f16", "tensors": tensors, "nodes": operations,
               "inputs": [ids[k] for k in cuts], "outputs": [ids[result]]}
    metadata = json.dumps(program, separators=(",", ":"), ensure_ascii=False).encode()
    return b"KZMLIR01" + struct.pack("<Q", len(metadata)) + metadata + blob


def check_player(path, nodes, params, cuts, shapes):
    """Le manifeste de lecture peut avoir un autre H×W. Vérifie opérandes, attributs et poids."""
    graph, blob = read_case(path)
    require(graph["family"] == "motion" and graph["io"] == "f16" and len(graph["inputs"]) == 9,
            "manifeste de fusion Union FP16 attendu")
    actual = {n["name"]: n for n in graph["nodes"] if "name" in n}
    binding = {}
    seen = set()
    for n in nodes:
        entry = actual.get(n.name)
        require(entry and entry["op"] == n.op_type and "offset" not in entry and
                len(entry["ins"]) == len(n.input) and len(entry["outs"]) == len(n.output),
                f"{n.name} absent des opérations Zig natives du manifeste")
        if n.op_type in ("ConvTranspose", "Conv"):
            stride = 2 if n.op_type == "ConvTranspose" else 1
            require(entry["i"] == [stride, stride, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0],
                    f"{n.name} ne correspond pas au témoin direct")
        for value, idx in zip([*n.input, *n.output], [*entry["ins"], *entry["outs"]], strict=True):
            require(idx == binding.setdefault(value, idx), f"arête différente pour {value}")
            if value not in params or value in seen:
                continue
            spec = graph["tensors"][idx]
            data = onnx.numpy_helper.to_array(params[value])
            start = spec["offset"]
            require(spec["dtype"] == "f16" and spec["dims"] == list(data.shape) and
                    blob[start:start + spec["size"]] == data.astype("<f2", copy=False).tobytes(),
                    f"constante différente entre le lecteur et le fragment : {value}")
            seen.add(value)
    require(len(set(binding.values())) == len(binding), "tenseurs fusionnés différemment dans le manifeste")
    actual_shapes = [graph["tensors"][binding[n]]["dims"] for n in cuts]
    require(all(a[:2] == b[:2] for a, b in zip(actual_shapes, shapes, strict=True)) and
            all(actual_shapes[0][axis] * shapes[1][axis] == actual_shapes[1][axis] * shapes[0][axis]
                for axis in (2, 3)),
            "géométrie des branches du manifeste différente du fragment")
    return {"file": str(path), "sha256": digest(path), "inputs": actual_shapes, "verified_nodes": len(nodes),
            "verified_weights": len(seen)}


def check_native(directory, layers, slopes, params, shape):
    require(list(map(int, (directory / "shape.txt").read_text().split())) == shape[2:],
            "résolution des entrées du banc natif différente de celle du modèle")
    weights = {k: onnx.numpy_helper.to_array(v) for k, v in params.items() if k in slopes}
    expected = np.asarray([weights[k].item() for k in slopes], dtype=np.float16)
    require(np.array_equal(np.loadtxt(directory.parent / "slopes.txt", dtype="<f2"), expected),
            "pentes PReLU différentes de celles de la capture")
    for (label, stage), n in layers.items():
        w, b = [onnx.numpy_helper.to_array(params[k]) for k in n.input[1:]]
        axes = (1, 2, 3, 0) if n.op_type == "ConvTranspose" else (0, 2, 3, 1)
        prefix = directory.parent / f"{label}{stage}"
        require(prefix.with_suffix(".f16").read_bytes() == w.transpose(axes).astype("<f2").tobytes() and
                prefix.with_suffix(".f32").read_bytes() == b.astype("<f4").tobytes(),
                f"poids ou biais différents de ceux de la capture : {n.name}")


def write_inputs(directory, cuts, shapes, native, captures):
    inputs = []
    archive = np.load(captures, allow_pickle=False) if captures else None
    try:
        for name, shape, label in zip(cuts, shapes, ("res", "up"), strict=True):
            if archive is not None:
                a = archive[name]
            else:
                h, w = shape[2:]
                raw = np.memmap(native / f"{label}.f16", "<f2", mode="r")
                a = raw.reshape(1, h, w, shape[1]).transpose(0, 3, 1, 2)
            require(a.dtype == np.float16 and list(a.shape) == shape and np.isfinite(a).all() and np.any(a),
                    f"forme, type ou valeurs invalides pour {name}")
            path = directory / f"{label}.fp16"
            a.astype("<f2", order="C", copy=False).tofile(path)
            inputs.append({"shape": shape, "file": path.name, "onnx": name, "sha256": digest(path)})
    finally:
        if archive is not None:
            archive.close()
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modele", type=Path, required=True, help="Fusion Union FP16 spécialisée du lecteur")
    parser.add_argument("--bloc", required=True, choices=["04", "05"])
    parser.add_argument("--manifeste-lecteur", type=Path, help=".mlir.kzir du lecteur, même modèle à une résolution quelconque")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--entrees-natives", type=Path, help="dossier shape.txt, res.f16, up.f16 du banc GridNet")
    inputs.add_argument("--captures", type=Path, help=".npz FP16 NCHW indexé par nom ONNX des deux activations")
    parser.add_argument("--sortie", type=Path, required=True)
    parser.add_argument("--frontal", type=Path, required=True)
    parser.add_argument("--banc", type=Path, help="binaire avec la commande measure-fragment")
    parser.add_argument("--plugin", type=Path)
    parser.add_argument("--passes", type=int, default=60)
    parser.add_argument("--chauffe", type=int, default=10)
    args = parser.parse_args()
    if bool(args.banc) != bool(args.plugin) or args.passes < 2 or args.chauffe < 1:
        parser.error("--banc requiert --plugin, --passes >= 2 et --chauffe >= 1")
    for key in ("modele", "sortie", "frontal", "banc", "plugin", "captures", "entrees_natives", "manifeste_lecteur"):
        if value := getattr(args, key):
            setattr(args, key, value.resolve())
    nodes, params, cuts, shapes, result, layers, slopes = gridnet(onnx.load(args.modele), args.bloc)
    player = check_player(args.manifeste_lecteur, nodes, params, cuts, shapes) if args.manifeste_lecteur else None
    if args.entrees_natives:
        check_native(args.entrees_natives, layers, slopes, params, shapes[0])
    args.sortie.mkdir(parents=True, exist_ok=False)
    spec = {"variants": ["direct", "phases"], "block": args.bloc, "source": str(args.modele),
            "source_sha256": digest(args.modele), "cut_output": result, "output": shapes[0],
            "input_source": str(args.entrees_natives or args.captures),
            "parameter_sha256": {k: hashlib.sha256(onnx.numpy_helper.to_array(params[k]).tobytes()).hexdigest()
                                 for k in sorted({i for n in nodes for i in n.input if i in params})},
            "inputs": write_inputs(args.sortie, cuts, shapes, args.entrees_natives, args.captures)}
    if player:
        spec["player_manifest"] = player
    for variant in spec["variants"]:
        path = args.sortie / f"{variant}.kzir"
        path.write_bytes(manifest(nodes, params, cuts, shapes, result, variant == "phases"))
        subprocess.run([args.frontal, path, args.sortie / f"{variant}.mlir"], check=True)
    (args.sortie / "case.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")
    if args.banc:
        measure(args, spec, args.banc)


if __name__ == "__main__":
    with essai_exclusif():
        main()
