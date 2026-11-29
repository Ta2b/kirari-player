#!/usr/bin/env python3
"""Aligne sur quatre canaux les entrées de la première convolution du dernier IFBlock de RIFE 4.25.

Chaque image garde son warp RGB + quatre caractéristiques. À la sortie, le pack
du bloc D1 devient RGBA, RGBA, F4, F4, t/m/0/0, état8, flot4. Les deux A valent
zéro. La convolution lit effectivement 32 canaux avec quatre tranches de poids
nulles. Les mots FP16 utiles et leur ordre relatif sont conservés.
"""
import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from grille_rife import check_source
from permutation_rife import attrs, read_manifest


MODEL = "rife_v4.25.onnx"
WEIGHT = "block4.conv0.0.0.weight"
PREFIX = "kirari_rife425_c32/"


def derive(source):
    if source.name != MODEL:
        raise ValueError(f"{MODEL} attendu")
    raw = source.read_bytes()
    model = onnx.load_model_from_string(raw)
    graph = model.graph
    dims = graph.input[0].type.tensor_type.shape.dim
    start = check_source(model, MODEL, dims[2].dim_value or -1, dims[3].dim_value or -1)
    upstream = {name: n for n in graph.node for name in n.output}
    weights = {v.name: v for v in graph.initializer}
    names = {s for n in graph.node for s in (n.name, *n.input, *n.output)} | weights.keys()
    if any(s.startswith(PREFIX) for s in names):
        raise ValueError("préfixe du dérivé déjà utilisé")

    def producer(name, op):
        n = upstream.get(name)
        if n is None or n.op_type != op or n.domain:
            raise ValueError(f"{name} doit provenir de {op}")
        return n

    def integers(name):
        v = weights.get(name)
        if v is None:
            v = attrs(producer(name, "Constant")).get("value")
        if v is None or v.data_type != TensorProto.INT64:
            raise ValueError(f"{name} doit être une constante INT64")
        return numpy_helper.to_array(v).tolist()

    (conv,) = [n for n in graph.node if WEIGHT in n.input]
    if (conv.op_type != "Conv" or conv.domain or list(conv.input[1:]) != [WEIGHT, "block4.conv0.0.0.bias"]
            or attrs(conv) != {"dilations": [1, 1], "group": 1, "kernel_shape": [3, 3],
                               "pads": [1, 1, 1, 1], "strides": [2, 2]}):
        raise ValueError("la convolution D1 attendue est absente")
    join = producer(conv.input[0], "Concat")
    if (len(join.input) != 6 or attrs(join) != {"axis": 1}
            or [n for n in graph.node if conv.input[0] in n.input] != [conv]
            or conv.input[0] in {v.name for v in graph.output}):
        raise ValueError("concaténation privée des six branches de D1 attendue")
    rgb, features, time, mask, state, flow = join.input
    rgb_view, features_view = producer(rgb, "Reshape"), producer(features, "Reshape")
    split = producer(rgb_view.input[0], "Split")
    previous = producer(mask, "Split")
    if (integers(rgb_view.input[1]) != [1, 6, 0, 0] or integers(features_view.input[1]) != [1, 8, 0, 0]
            or attrs(rgb_view).get("allowzero", 0) or attrs(features_view).get("allowzero", 0)
            or list(split.output) != [rgb_view.input[0], features_view.input[0]] or attrs(split) != {"axis": 1}
            or integers(split.input[1]) != [3, 4] or time != start.output[1] or previous.name != "/block3/Split"
            or attrs(previous) != {"axis": 1} or list(previous.output[1:]) != [mask, state]
            or integers(previous.input[1]) != [4, 1, 8] or producer(flow, "Add").name != "/Add_5"):
        raise ValueError("canaux de couleur, de caractéristiques ou de mouvement du bloc D1 inattendus")
    rounded = producer(split.input[0], "Cast")
    warp = producer(rounded.input[0], "GridSample")
    if (attrs(rounded) != {"to": TensorProto.FLOAT16} or warp.name != "/GridSample_3"
            or attrs(warp) != {"align_corners": 1, "mode": b"bilinear", "padding_mode": b"border"}):
        raise ValueError("dernier warp bilinéaire et arrondi FP16 attendus")

    # Deux coupures dans le bloc RGB, puis deux zéros après t/m. Le filtrage conserve
    # les contributions non nulles dans leur ordre d'origine, pour chaque sortie et chaque tap.
    destinations = [0, 1, 2, 4, 5, 6, *range(8, 18), *range(20, 32)]
    w = weights[WEIGHT]
    padded = np.zeros((16, 32, 3, 3), dtype="<f2")
    padded[:, destinations, :, :] = numpy_helper.to_array(w)
    w.CopyFrom(numpy_helper.from_array(padded, WEIGHT))
    graph.initializer.extend([
        numpy_helper.from_array(np.array([3, 3], dtype=np.int64), PREFIX + "coupe"),
        numpy_helper.from_array(np.array(0, dtype=np.float16), PREFIX + "zero"),
    ])
    a, b = PREFIX + "rgb_a", PREFIX + "rgb_b"
    plane = PREFIX + "plan_nul"
    pair = PREFIX + "deux_plans_nuls"
    shape = PREFIX + "forme"
    pair_shape = PREFIX + "forme_paire"
    joined = PREFIX + "entree32"
    pack = [
        helper.make_node("Split", [rgb, PREFIX + "coupe"], [a, b], name=PREFIX + "couleurs", axis=1),
        helper.make_node("Shape", [time], [shape], name=shape),
        helper.make_node("Expand", [PREFIX + "zero", shape], [plane], name=plane),
        helper.make_node("Shape", [start.output[2]], [pair_shape], name=pair_shape),
        helper.make_node("Expand", [PREFIX + "zero", pair_shape], [pair], name=pair),
        helper.make_node("Concat", [a, plane, b, plane, features, time, mask, pair, state, flow],
                         [joined], name=joined, axis=1),
    ]
    old = conv.input[0]
    conv.input[0] = joined
    nodes = [out for n in graph.node for out in (pack if n == join else [n])]
    del graph.node[:]
    graph.node.extend(nodes)
    for v in graph.value_info:
        if v.name == old:
            v.name = joined
            v.type.tensor_type.shape.dim[1].dim_value = 32
    meta = {p.key: p.value for p in model.metadata_props}
    meta["kirari.rife.source_sha256"] = hashlib.sha256(raw).hexdigest()
    helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def verify_for_bench(path, source):
    if path.name != MODEL or path.read_bytes() != derive(source):
        raise ValueError(f"{path} doit être le dérivé C32 de {source}")
    return {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}


def verify_manifest(module, channels=32):
    program = read_manifest(Path(str(module) + ".kzir"))
    nodes, tensors = program["nodes"], program["tensors"]
    blocks = [n for n in nodes if n["op"] == "KirariIFBlock"]
    encoders = [n for n in nodes if n["op"] == "KirariEncoder"]
    if (len(blocks) != 5 or len(encoders) != 1 or encoders[0]["i"] != [1]
            or any(n["i"] != [255, 1] for n in blocks)
            or any(n.get("upsample_phases") for n in nodes if n["op"] == "Resize")):
        raise ValueError(f"{module} : les deux modèles exigent les seules convolutions transposées par phases")
    name = PREFIX + "entree32" if channels == 32 else "/Concat_5"
    joined = [n for n in nodes if n["op"] == "Concat" and n["name"] == name]
    block = blocks[-1]
    h, w = tensors[program["inputs"][0]]["dims"][2:]
    x, weights = [tensors[k] for k in block["ins"][:2]]
    if (len(joined) != 1 or joined[0]["outs"] != block["ins"][:1] or x["dims"] != [1, channels, h, w]
            or weights["dims"] != [16, channels, 3, 3] or x["dtype"] != "f16" or weights["dtype"] != "f16"):
        raise ValueError(f"{module} : D1 doit consommer directement le pack et les poids C{channels}")
    return h, w


def verify_executable(path, channels):
    from pjrt_hlo import fields, varint
    from plans_cudnn import convolution_plans, pjrt_path

    def packed(data):
        sizes = []
        at = 0
        while at < len(data):
            size, at = varint(data, at)
            sizes.append(size)
        return sizes

    def shape(data):
        s = dict(fields(data))
        layout = dict(fields(s[5]))
        return s[2], packed(s[3]), packed(layout[1])

    path = pjrt_path(path)
    if ".mlir." not in path.name:
        raise ValueError(f"{path} : nom de cache Kirari attendu")
    module = path.with_name(path.name.rsplit(".mlir.", 1)[0] + ".mlir")
    h, w = verify_manifest(module, channels)
    expected = [[1, h, w, channels], [16, 3, 3, channels], [1, (h + 1) // 2, (w + 1) // 2, 16]]
    matches = []
    for name, (descriptor, _) in convolution_plans(path).items():
        tensors = dict(descriptor[0])
        observed = [shape(tensors[k]) for k in (3, 4, 5)]
        if all(s == (10, dims, [3, 2, 1, 0]) for s, dims in zip(observed, expected, strict=True)):
            matches.append(name)
    if len(matches) != 1:
        raise ValueError(f"{path} : un unique thunk cuDNN NHWC FP16 de formes {expected} attendu, trouvé {matches}")
    print(f"{matches[0]} : cuDNN lit le pack physique C{channels} et les poids OHWI, formes {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    make = sub.add_parser("deriver")
    make.add_argument("--source", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True, help="nouveau répertoire du modèle dérivé")
    check = sub.add_parser("manifeste")
    check.add_argument("module", type=Path, help="module .mlir et son .kzir adjacent")
    check.add_argument("--canaux", type=int, choices=[28, 32], required=True)
    binary = sub.add_parser("executable", help="contrôler le manifeste et les trois formes physiques du thunk cuDNN")
    binary.add_argument("cache", type=Path, help="cache .pjrt ou profil en contenant un seul")
    binary.add_argument("--canaux", type=int, choices=[28, 32], required=True)
    args = parser.parse_args()
    try:
        if args.action == "manifeste":
            verify_manifest(args.module, args.canaux)
            print(f"{args.module} : D1 C{args.canaux}, cinq IFBlocks et encodeur par phases")
            return
        if args.action == "executable":
            verify_executable(args.cache, args.canaux)
            return
        if args.out.exists() or args.out.is_symlink():
            raise ValueError(f"destination déjà utilisée : {args.out}")
        data = derive(args.source)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
            stage = Path(temp) / "modele"
            stage.mkdir()
            (stage / MODEL).write_bytes(data)
            stage.rename(args.out)
        print(args.out / MODEL)
    except (ValueError, OSError, onnx.checker.ValidationError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
