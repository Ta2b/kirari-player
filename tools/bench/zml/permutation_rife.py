#!/usr/bin/env python3
"""Dérive le RIFE 4.22 lite de banc en conservant les sept plans de chaque image contigus avant block3."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import grille_rife


MODEL = "rife_v4.22_lite.onnx"
WEIGHT = "block3.conv0.0.0.weight"
PREFIX = "kirari_rife_ab/"


def attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def reorder(model):
    graph = model.graph
    upstream = {t: n for n in graph.node for t in n.output}
    weights = {t.name: t for t in graph.initializer}
    observed = {v.name for v in graph.output}

    def producer(t, op):
        n = upstream.get(t)
        if n is None or n.op_type != op or n.domain:
            raise ValueError(f"{t} : producteur ONNX {op} attendu")
        return n

    def single_use(t, n):
        users = [k for k in graph.node if t in k.input]
        if t in observed or len(users) != 1 or users[0] != n:
            raise ValueError(f"{t} doit être privé de {n.name}")

    def ints(t):
        data = weights.get(t)
        if data is None:
            data = attrs(producer(t, "Constant")).get("value")
        if data is None or data.data_type != TensorProto.INT64:
            raise ValueError(f"{t} : constante INT64 attendue")
        return numpy_helper.to_array(data).tolist()

    def reshape(t, shape):
        n = producer(t, "Reshape")
        if len(n.input) != 2 or attrs(n).get("allowzero", 0) != 0 or ints(n.input[1]) != shape:
            raise ValueError(f"{n.name} : Reshape {shape} attendu")
        return n

    def cast(t, dtype):
        n = producer(t, "Cast")
        if len(n.input) != 1 or attrs(n).get("to") != dtype:
            raise ValueError(f"{n.name} : mauvais type au point d’arrondi du warp")
        return n.input[0]

    layers = [n for n in graph.node if not n.domain and n.op_type == "Conv" and WEIGHT in n.input]
    if len(layers) != 1 or len(layers[0].input) != 3 or layers[0].input[1] != WEIGHT:
        raise ValueError("première convolution du dernier IFBlock introuvable")
    conv = layers[0]
    single_use(WEIGHT, conv)
    if attrs(conv) != {"dilations": [1, 1], "group": 1, "kernel_shape": [3, 3],
                       "pads": [1, 1, 1, 1], "strides": [2, 2]}:
        raise ValueError(f"{conv.name} : convolution stride 2 attendue")
    join = producer(conv.input[0], "Concat")
    single_use(conv.input[0], conv)
    if len(join.input) != 6 or attrs(join).get("axis") != 1:
        raise ValueError(f"{join.name} : concaténation des six entrées du bloc attendue")
    rgb, features = reshape(join.input[0], [1, 6, 0, 0]), reshape(join.input[1], [1, 8, 0, 0])
    split = producer(rgb.input[0], "Split")
    if (len(split.input) != 2 or list(split.output) != [rgb.input[0], features.input[0]] or
            attrs(split).get("axis") != 1 or ints(split.input[1]) != [3, 4]):
        raise ValueError("le warp doit être découpé en RGB et quatre plans de caractéristiques")
    for view in (rgb, features):
        single_use(view.input[0], view)
        single_use(view.output[0], join)
    # La nouvelle vue part après le même arrondi FP16. Le GridSample et sa grille sont inchangés.
    rounded = split.input[0]
    warp = producer(cast(rounded, TensorProto.FLOAT16), "GridSample")
    if attrs(warp) != {"align_corners": 1, "mode": b"bilinear", "padding_mode": b"border"}:
        raise ValueError(f"{warp.name} : warp bilinéaire border attendu")
    source = producer(cast(warp.input[0], TensorProto.FLOAT), "Concat")
    if len(source.input) != 2 or attrs(source).get("axis") != 1:
        raise ValueError("concaténation RGB et caractéristiques de chaque image attendue")
    reshape(source.input[0], [2, 3, 0, 0])
    encoder = producer(source.input[1], "ConvTranspose")
    if encoder.input[1] != "encode.cnn3.weight":
        raise ValueError("le warp doit lire les quatre plans de l’encodeur partagé")

    # Anciens indices des entrées dans le nouvel ordre [RGB A, traits A, RGB B, traits B, autres].
    old = [0, 1, 2, 6, 7, 8, 9, 3, 4, 5, *range(10, 28)]
    w = weights[WEIGHT]
    if w.data_type != TensorProto.FLOAT16 or list(w.dims) != [16, 28, 3, 3] or not w.HasField("raw_data"):
        raise ValueError(f"{WEIGHT} : 16 × 28 × 3 × 3 mots FP16 attendus")
    words = np.frombuffer(w.raw_data, dtype="<u2").reshape(w.dims)
    permuted = np.take(words, old, axis=1)
    if not np.array_equal(np.take(permuted, np.argsort(old), axis=1), words):
        raise ValueError("les mots des filtres ne sont pas inversibles bit à bit")
    w.raw_data = permuted.tobytes()

    names = {t for n in graph.node for t in (n.name, *n.input, *n.output)} | weights.keys()
    if any(t.startswith(PREFIX) for t in names):
        raise ValueError("préfixe de la variante déjà utilisé")
    graph.initializer.append(numpy_helper.from_array(np.array([1, 14, 0, 0], np.int64), PREFIX + "shape"))
    joined = PREFIX + "pixels"
    packed = helper.make_node("Reshape", [rounded, PREFIX + "shape"], [joined], name=PREFIX + "Reshape")
    old_outputs = set(split.output) | {rgb.output[0], features.output[0]}
    nodes = []
    for n in graph.node:
        if n == join:
            nodes.append(packed)
            n.input[:] = [joined, *n.input[2:]]
        if not old_outputs.intersection(n.output):
            nodes.append(n)
    del graph.node[:]
    graph.node.extend(nodes)
    infos = [v for v in graph.value_info if v.name not in old_outputs]
    del graph.value_info[:]
    graph.value_info.extend(infos)


def derive(source, grid=None):
    if source.name != MODEL:
        raise ValueError(f"seul {MODEL} est pris en charge")
    raw = source.read_bytes()
    model = onnx.load_model_from_string(raw)
    if grid is None:
        dims = model.graph.input[0].type.tensor_type.shape.dim
        grille_rife.check_source(model, MODEL, dims[2].dim_value or -1, dims[3].dim_value or -1)
    else:
        h, w = grid
        if not grille_rife.valid_size(h, w):
            raise ValueError("la grille demande des dimensions rembourrées RIFE valides")
        x, dx = grille_rife.mesh_axis(w)
        y, dy = grille_rife.mesh_axis(h)
        model = onnx.load_model_from_string(grille_rife.derived(source, h, w, (x, y, dx, dy)))
    reorder(model)
    meta = {p.key: p.value for p in model.metadata_props}
    meta["kirari.rife.source_sha256"] = hashlib.sha256(raw).hexdigest()
    meta["kirari.rife.block3.channel_order"] = "rgbA,featuresA,rgbB,featuresB,t,mask,features,flow"
    helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def verify_for_bench(path, source):
    if path.name != MODEL:
        raise ValueError(f"le dérivé doit garder le nom {MODEL}")
    candidate = path.read_bytes()
    model = onnx.load_model_from_string(candidate)
    dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    if len(dims) != 4 or dims[0] != 1 or dims[1] not in (7, 11):
        raise ValueError("entrée RIFE à sept ou onze plans attendue")
    if candidate != derive(source, dims[2:] if dims[1] == 7 else None):
        raise ValueError(f"{path} : le graphe ou les mots FP16 diffèrent de la permutation de {source}")
    return {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "entree": dims, "convolution": WEIGHT}


def read_manifest(path):
    with path.open("rb") as stream:
        if stream.read(8) != b"KZMLIR01":
            raise ValueError(f"{path} : manifeste du frontal absent")
        n = int.from_bytes(stream.read(8), "little")
        return json.loads(stream.read(n))


def verify_manifest(module, candidate):
    program = read_manifest(Path(str(module) + ".kzir"))
    shape = program["tensors"][program["inputs"][0]]["dims"]
    expected = candidate["entree"]
    if len(program["inputs"]) != 1 or shape[:2] != expected[:2] or (expected[1] == 7 and shape != expected):
        raise ValueError(f"{module} : dimensions effectives différentes du graphe réordonné")
    nodes = program["nodes"]
    views = [n for n in nodes if n["op"] == "Reshape" and n["name"] == PREFIX + "Reshape"]
    if len(views) != 1 or program["tensors"][views[0]["outs"][0]]["dims"] != [1, 14, *shape[2:]]:
        raise ValueError(f"{module} : vue du warp à quatorze canaux absente")
    joined = [n for n in nodes if n["op"] == "Concat" and n["ins"][0] == views[0]["outs"][0]]
    blocks = [n for n in nodes if n["op"] == "KirariIFBlock"]
    if len(joined) != 1 or len(blocks) != 4 or blocks[-1]["ins"][0] != joined[0]["outs"][0]:
        raise ValueError(f"{module} : la vue n’atteint pas le dernier IFBlock")
    compact = [(n["name"], n["compact"]["factor"]) for n in nodes if n.get("compact")]
    if compact != [("/block1/Resize", 4)]:
        raise ValueError(f"{module} : warp compact de RIFE 4.22 lite absent")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="ONNX original à onze plans")
    parser.add_argument("--out", type=Path, required=True, help="nouveau répertoire du modèle dérivé")
    parser.add_argument("--grille", type=int, nargs=2, metavar=("HAUTEUR", "LARGEUR"),
                        help="facultatif, reprend le même maillage que grille_rife.py")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error(f"destination déjà utilisée : {args.out}")
    try:
        data = derive(args.source, args.grille)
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
