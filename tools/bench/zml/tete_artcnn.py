#!/usr/bin/env python3
"""Compose les deux convolutions linéaires de la tête ArtCNN pour le banc du frontal ZML.

Le premier résultat sert aussi au résidu. La seconde convolution reste celle des poids
d'origine sur le pourtour, où son remplissage par zéro intervient après la première.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def fold(model):
    graph = model.graph
    nodes = list(graph.node)
    weights = {p.name: numpy_helper.to_array(p) for p in graph.initializer}
    producers = {output: n for n in nodes for output in n.output}
    second = producers["luma/Conv_1"]
    first = producers["luma/Conv_0"]
    for node in (first, second):
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if (node.op_type != "Conv" or len(node.input) != 3 or
                attrs != {"strides": [1, 1], "dilations": [1, 1], "auto_pad": b"SAME_UPPER"}):
            raise ValueError(f"{node.name} ne correspond pas à la tête 3×3 d’ArtCNN")
    w0, b0 = (weights[k] for k in first.input[1:])
    w1, b1 = (weights[k] for k in second.input[1:])
    c = len(b0)
    if (c not in (16, 32) or first.input[0] != "y" or second.input[0] != first.output[0] or
            w0.shape != (c, 1, 3, 3) or w1.shape != (c, c, 3, 3) or b1.shape != (c,) or
            any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (w0, b0, w1, b1))):
        raise ValueError("poids ou entrée différents des deux modèles ArtCNN du catalogue")
    prefix = "kirari_artcnn_tete/"
    # Corrélations ONNX successives. Les déplacements des deux filtres s’ajoutent.
    combined = np.zeros((c, 1, 5, 5), np.float64)
    for y in range(3):
        for x in range(3):
            combined[:, :, y:y+3, x:x+3] += np.einsum("oc,cihw->oihw", w1[:, :, y, x], w0, dtype=np.float64)
    bias = b1.astype(np.float64) + np.einsum("ockl,c->o", w1, b0, dtype=np.float64)
    new_nodes = []

    def constant(name, values):
        name = prefix + name
        graph.initializer.append(numpy_helper.from_array(values, name))
        return name

    def operation(op, name, ins, **attrs):
        output = prefix + name
        new_nodes.append(helper.make_node(op, ins, [output], name=output, **attrs))
        return output

    inner = operation("Conv", "interieur", [first.input[0],
                      constant("filtre_5x5", combined.astype(np.float32)),
                      constant("biais", bias.astype(np.float32))], pads=[1, 1, 1, 1])
    edges = {}
    for edge, axis, start, end, pads in (
        ("haut", 2, 0, 2, [1, 1, 0, 1]), ("bas", 2, -2, 2**31-1, [0, 1, 1, 1]),
        ("gauche", 3, 0, 2, [0, 1, 0, 0]), ("droite", 3, -2, 2**31-1, [0, 0, 0, 1]),
    ):
        params = [constant(edge + "_" + key, np.array([v], dtype=np.int64))
                  for key, v in (("debut", start), ("fin", end), ("axe", axis))]
        stripe = operation("Slice", edge + "_entree", [first.output[0], *params])
        edges[edge] = operation("Conv", edge, [stripe, *second.input[1:]], pads=pads)
    middle = operation("Concat", "assemble_largeur", [edges["gauche"], inner, edges["droite"]], axis=3)
    new_nodes.append(helper.make_node("Concat", [edges["haut"], middle, edges["bas"]], list(second.output),
                                      name=prefix + "assemble_hauteur", axis=2))
    index = nodes.index(second)
    del graph.node[:]
    graph.node.extend(nodes[:index] + new_nodes + nodes[index+1:])
    onnx.checker.check_model(model)


def derive(raw):
    model = onnx.load_model_from_string(raw)
    fold(model)
    return model.SerializeToString()


def verify_for_bench(path, source):
    raw = source.read_bytes()
    if path.read_bytes() != derive(raw):
        raise ValueError(f"{path} doit être le dérivé ArtCNN de {source}")
    return {"source": str(source), "source_sha256": hashlib.sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("sortie", type=Path, help="fichier ONNX neuf")
    args = parser.parse_args()
    raw = args.source.read_bytes()
    encoded = derive(raw)
    with args.sortie.open("xb") as file:
        file.write(encoded)
    print(json.dumps({"source": str(args.source), "sha256_source": hashlib.sha256(raw).hexdigest(),
                      "candidat": str(args.sortie), "sha256_candidat": hashlib.sha256(encoded).hexdigest()}))


if __name__ == "__main__":
    main()
