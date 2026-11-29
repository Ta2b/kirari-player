#!/usr/bin/env python3
"""Additionne les deux premiers flots de RIFE 4.25 sur leur grille commune au huitième.

Le dérivé conserve l'interface et les poids du catalogue. Le premier warp continue à
lire le flot du bloc 0. Seule la somme utilisée à partir du bloc 2 est réécrite.
La linéarité de Resize vaut en réels ; les deux arrondis FP16 initiaux changent.
"""
import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from grille_rife import check_source
from permutation_rife import read_manifest


MODEL = "rife_v4.25.onnx"
PREFIX = "kirari_rife425_flot/"


def derive(source):
    if source.name != MODEL:
        raise ValueError(f"{MODEL} attendu")
    raw = source.read_bytes()
    model = onnx.load_model_from_string(raw)
    graph = model.graph
    shape = graph.input[0].type.tensor_type.shape.dim
    check_source(model, MODEL, shape[2].dim_value or -1, shape[3].dim_value or -1)
    producers = {out: n for n in graph.node for out in n.output if out}
    initializers = {v.name: v for v in graph.initializer}
    if any(s.startswith(PREFIX) for s in (*producers, *initializers)):
        raise ValueError("préfixe du dérivé déjà utilisé")

    def producer(out, op):
        n = producers.get(out)
        if n is None or n.op_type != op or n.domain:
            raise ValueError(f"{out} ne provient pas de {op}")
        return n

    def attr(n, name):
        return next((helper.get_attribute_value(a) for a in n.attribute if a.name == name), None)

    def constant(name):
        t = initializers.get(name)
        if t is None:
            t = attr(producer(name, "Constant"), "value")
        if t is None:
            raise ValueError(f"constante attendue pour {name}")
        return numpy_helper.to_array(t).tolist()

    def cast_input(name, dtype):
        n = producer(name, "Cast")
        if attr(n, "to") != dtype:
            raise ValueError(f"{name} : mauvais type de conversion")
        return n.input[0]

    def branch(flow, index):
        mul = producer(flow, "Mul")
        if len(mul.input) != 2 or constant(mul.input[1]) != 8:
            raise ValueError("gain de flot ×8 absent")
        split = producer(mul.input[0], "Split")
        if (split.output[0] != mul.input[0] or attr(split, "axis") != 1
                or constant(split.input[1]) != [4, 1, 8]):
            raise ValueError("les quatre premiers des treize plans de la tête doivent porter le flot")
        up = split.input[0]
        promoted = producers[up].op_type == "Cast"
        resize = producer(cast_input(up, TensorProto.FLOAT16) if promoted else up, "Resize")
        if (list(resize.input[1:2]) != [""] or len(resize.input) != 3
                or constant(resize.input[2]) != [1, 1, 8, 8]
                or attr(resize, "coordinate_transformation_mode") != b"half_pixel"
                or attr(resize, "mode") != b"linear"):
            raise ValueError("agrandissement linéaire half_pixel ×8 attendu")
        head = cast_input(resize.input[0], TensorProto.FLOAT) if promoted else resize.input[0]
        shuffle = producer(head, "DepthToSpace")
        if (shuffle.name != f"/block{index}/lastconv/lastconv.1/DepthToSpace"
                or attr(shuffle, "mode") != b"CRD" or attr(shuffle, "blocksize") != 2):
            raise ValueError(f"tête du bloc {index} non reconnue")
        return head, resize.input[2]

    add = next((n for n in graph.node if n.name == "/Add_1" and n.op_type == "Add" and not n.domain), None)
    if add is None or len(add.input) != 2 or len(add.output) != 1:
        raise ValueError("somme des deux premiers flots absente")
    first, scales = branch(add.input[0], 0)
    second, _ = branch(add.input[1], 1)
    cuts = PREFIX + "coupe"
    gain = PREFIX + "gain"
    graph.initializer.extend([
        numpy_helper.from_array(np.array([4, 9], dtype=np.int64), cuts),
        numpy_helper.from_array(np.array(8, dtype=np.float32), gain),
    ])
    replacement = []

    def emit(op, name, ins, outs, **attrs):
        replacement.append(helper.make_node(op, ins, outs, name=PREFIX + name, **attrs))

    taps = []
    for k, head in enumerate((first, second)):
        flow = PREFIX + f"flot{k}"
        emit("Split", f"coupe{k}", [head, cuts], [flow, PREFIX + f"attributs{k}"], axis=1)
        taps.append(flow + "_fp32")
        emit("Cast", f"float{k}", [flow], taps[-1:], to=TensorProto.FLOAT)
    emit("Add", "somme", taps, [PREFIX + "somme"])
    emit("Resize", "montee", [PREFIX + "somme", "", scales], [PREFIX + "montee"],
         mode="linear", coordinate_transformation_mode="half_pixel")
    emit("Mul", "gain8", [PREFIX + "montee", gain], [PREFIX + "multiplie"])
    emit("Cast", "flot_fp16", [PREFIX + "multiplie"], list(add.output), to=TensorProto.FLOAT16)
    nodes = [out for n in graph.node for out in (replacement if n == add else [n])]
    del graph.node[:]
    graph.node.extend(nodes)
    meta = {p.key: p.value for p in model.metadata_props}
    meta["kirari.rife.source_sha256"] = hashlib.sha256(raw).hexdigest()
    helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def verify_for_bench(path, source):
    if path.name != MODEL or path.read_bytes() != derive(source):
        raise ValueError(f"{path} diffère du dérivé des deux flots de {source}")
    return {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}


def verify_manifest(module):
    program = read_manifest(Path(str(module) + ".kzir"))
    nodes = program["nodes"]
    hi = program["tensors"][program["inputs"][0]]["dims"]
    if len(hi) != 4 or hi[:2] != [1, 11] or len([n for n in nodes if n["op"] == "KirariIFBlock"]) != 5:
        raise ValueError(f"{module} : les cinq blocs et l'entrée à onze plans doivent être reconnus")
    found = {n["name"]: n for n in nodes if n["name"].startswith(PREFIX)}
    add = found.get(PREFIX + "somme", {})
    up = found.get(PREFIX + "montee", {})
    if (add.get("op") != "Add" or up.get("op") != "Resize" or up.get("f") != [8, 8]
            or add["outs"] != up["ins"][:1]):
        raise ValueError(f"{module} : somme basse résolution suivie de son Resize ×8 absente")
    for node, dims in ((add, [1, 4, hi[2] // 8, hi[3] // 8]), (up, [1, 4, *hi[2:]])):
        t = program["tensors"][node["outs"][0]]
        if t["dims"] != dims or t["dtype"] != "f32":
            raise ValueError(f"{module} : {node['name']} doit produire {dims} FP32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="nouveau répertoire du modèle dérivé")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error(f"destination déjà utilisée : {args.out}")
    try:
        data = derive(args.source)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
            stage = Path(temp) / "modele"
            stage.mkdir()
            (stage / MODEL).write_bytes(data)
            stage.rename(args.out)
    except (ValueError, OSError, onnx.checker.ValidationError) as err:
        parser.error(str(err))
    print(args.out / MODEL)


if __name__ == "__main__":
    main()
