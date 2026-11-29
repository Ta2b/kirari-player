#!/usr/bin/env python3
"""Compare la tête GridNet 02→03 entière et sa production séquentielle par bandes de 96 lignes.

Les deux convolutions et les PReLU sont émises par le frontal Zig depuis les nœuds ONNX.
Deux lignes intermédiaires passent à la bande suivante. Une seule image est reconstruite.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import onnx

from couche_span import digest
from d2_rife import measure
from grille_union import check_player, manifest, require
from serie import essai_exclusif

BAND = 96
HEIGHT, WIDTH = 576, 960
PREFIX = "/fusionnet/residual_model_head0/residual_model_head0."


def head(path, fixtures):
    graph = onnx.load(path).graph
    nodes = {n.name: n for n in graph.node}
    params = {p.name: p for p in graph.initializer}
    require([n.name for n in graph.input] == ["half0", "half1", "time"] +
            [f"warped{s}_{d}" for s in (0, 1) for d in (1, 2, 3)] and
            [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim] == [1, 3, HEIGHT, WIDTH],
            "fusion Union spécialisée 1920 × 1152 attendue")
    concat = nodes["/Concat"]
    require(list(concat.input) == ["/Slice_output_0", "/ifnet/Add_16_output_0", "/Slice_1_output_0"] and
            concat.op_type == "Concat" and onnx.helper.get_attribute_value(concat.attribute[0]) == 1,
            "raccord RGB, IFNet, RGB différent")
    x, = concat.output
    previous = x
    stages = []
    actual_slopes = []
    for i, stage in enumerate((0, 2)):
        pre = PREFIX + f"{stage}/"
        relu, neg, neg_relu, mul, sub = [nodes[pre + op] for op in ("Relu", "Neg", "Relu_1", "Mul", "Sub")]
        n = nodes[PREFIX + f"{stage + 1}/Conv"]
        slope, = [k for k in mul.input if k in params]
        require(list(relu.input) == list(neg.input) == [previous] and list(neg_relu.input) == list(neg.output)
                and set(mul.input) == {slope, neg_relu.output[0]} and list(sub.input) == [relu.output[0], mul.output[0]]
                and n.input[0] == sub.output[0], "topologie PReLU ou entrée de convolution différente")
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        require(attrs == {"dilations": [1, 1], "group": 1, "kernel_shape": [3, 3],
                          "pads": [1] * 4, "strides": [1, 1]}, "attributs de convolution différents")
        w, b = [onnx.numpy_helper.to_array(params[k]) for k in n.input[1:]]
        require(w.shape == (64, 9 if i == 0 else 64, 3, 3) and b.shape == (64,), "poids hors géométrie")
        expected = np.pad(w, ((0, 0), (0, 7), (0, 0), (0, 0))) if i == 0 else w
        require((fixtures / f"model/w{i}.f16").read_bytes() == expected.transpose(0, 2, 3, 1).astype("<f2").tobytes()
                and (fixtures / f"model/b{i}.f32").read_bytes() == b.astype("<f4").tobytes(), "poids différents de la capture")
        actual_slopes.append(onnx.numpy_helper.to_array(params[slope]).item())
        stages.append([relu, neg, neg_relu, mul, sub, n])
        previous, = n.output
    require((fixtures / "model/slopes.f32").read_bytes() == np.asarray(actual_slopes, "<f4").tobytes(), "pentes différentes")
    addition = nodes["/fusionnet/Add"]
    skip = nodes["/fusionnet/residual_model_head1/residual_model_head1.3/Conv"].output[0]
    require(addition.op_type == "Add" and list(addition.input) == [previous, skip], "raccord résiduel différent")
    stages[1].append(addition)
    return stages, params, x, skip


def tensor(c, h, w):
    return f"tensor<1x{c}x{h}x{w}xf16>"


def part(directory, frontend, key, nodes, params, cuts, shapes, pads):
    def convolution(n, dims):
        top, bottom = pads[n.name]
        return ([1, 1, 1, 1, top, 1, bottom, 1, 0, 0, 1, 0], [1, 64, dims[0][2] + top + bottom - 2, dims[0][3]])

    path = directory / f"{key}.kzir"
    path.write_bytes(manifest(nodes, params, cuts, shapes, nodes[-1].output[0], convolution=convolution))
    target = directory / f"{key}.mlir"
    subprocess.run([frontend, path, target], check=True)
    return target


def private(path, name):
    lines = re.sub(r"#loc\d*\b", lambda m: f"#{name}_{m[0][1:]}", path.read_text()).splitlines()
    aliases = [line for line in lines if line.startswith("#")]
    begin, = [i for i, line in enumerate(lines) if line.startswith("  func.func @main(")]
    end = next(i for i in range(begin + 1, len(lines)) if lines[i].startswith("  }"))
    function = lines[begin:end + 1]
    function[0] = function[0].replace("func.func @main", "func.func private @" + name)
    return aliases, function


def striped(directory, frontend, graph, h, w):
    stages, params, x, skip = graph
    p, c = stages
    mid = p[-1].output[0]
    conv0 = p[-1].name
    conv1 = c[-2].name
    shape = lambda channels, rows: [1, channels, rows, w]
    part(directory, frontend, "direct", p + c, params, [x, skip], [shape(9, h), shape(64, h)],
         {conv0: (1, 1), conv1: (1, 1)})
    full, rgb = tensor(64, h, w), tensor(9, h, w)
    saved = tensor(64, 2, w)
    last = ((h - 1) // BAND) * BAND
    require(last >= BAND and h - last >= 2, "cette coupe exige au moins deux bandes, la dernière d'au moins deux lignes")
    aliases, functions = [], []
    code = [f"  func.func @main(%x: {rgb}, %skip: {full}) -> {full} {{"]
    emit = code.append
    for name, value in (("z", 0), ("step", BAND), ("last", last)):
        emit(f"    %{name} = stablehlo.constant dense<{value}> : tensor<i32>")
    emit("    %zero = stablehlo.constant dense<0.0> : tensor<f16>")
    emit(f"    %empty = stablehlo.broadcast_in_dim %zero, dims = [] : (tensor<f16>) -> {full}")

    def fragment(key, n, cuts, shapes, conv, top, bottom):
        path = part(directory, frontend, key, n, params, cuts, shapes, {conv: (int(top), int(bottom))})
        a, f = private(path, key)
        aliases.extend(a)
        functions.extend(f)

    def cut(source, target, idx, channels, rows):
        fulltype = tensor(channels, h, w)
        emit(f'    {target} = "stablehlo.dynamic_slice"({source}, %z, %z, {idx}, %z) '
             f'{{slice_sizes = array<i64: 1, {channels}, {rows}, {w}>}} : '
             f'({fulltype}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {tensor(channels, rows, w)}')

    def strip(key, index, state, prev, size, first=False, final=False):
        # Après la première bande, prev contient déjà les lignes [y-1,y+1[.
        # La source RGB commence à y pour la convolution de la nouvelle ligne y+1.
        fresh = size + int(first) - int(final)
        inp = fresh + 2 - int(first) - int(final)
        top, bot = first, final
        entire = fresh + (0 if first else 2)
        fragment("p" + key, p, [x], [shape(9, inp)], conv0, top, bot)
        fragment("c" + key, c, [mid, skip], [shape(64, entire), shape(64, size)], conv1, top, bot)
        src, res, new, buf, out = [f"%{key}_{n}" for n in ("rgb", "skip", "fresh", "halo", "out")]
        cut("%x", src, index, 9, inp)
        cut("%skip", res, index, 64, size)
        emit(f"    {new} = func.call @p{key}({src}) : ({tensor(9, inp, w)}) -> {tensor(64, fresh, w)}")
        if first:
            buf = new
        else:
            emit(f"    {buf} = stablehlo.concatenate {prev}, {new}, dim = 2 : "
                 f"({saved}, {tensor(64, fresh, w)}) -> {tensor(64, entire, w)}")
        output = tensor(64, size, w)
        emit(f"    {out} = func.call @c{key}({buf}, {res}) : ({tensor(64, entire, w)}, {output}) -> {output}")
        image = f"%{key}_image"
        emit(f'    {image} = "stablehlo.dynamic_update_slice"({state}, {out}, %z, %z, {index}, %z) : '
             f'({full}, {output}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {full}')
        carry = f"%{key}_carry"
        if not final:
            emit(f"    {carry} = stablehlo.slice {new} [0:1, 0:64, {fresh - 2}:{fresh}, 0:{w}] : "
                 f"({tensor(64, fresh, w)}) -> {saved}")
        return image, carry

    image, carry = strip("haut", "%z", "%empty", None, BAND, first=True)
    if last > BAND:
        emit(f"    %loop:3 = stablehlo.while(%i = %step, %acc = {image}, %prev = {carry}) : tensor<i32>, {full}, {saved}")
        emit("    cond {")
        emit("      %more = stablehlo.compare LT, %i, %last, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>")
        emit("      stablehlo.return %more : tensor<i1>")
        emit("    } do {")
        image, carry = strip("centre", "%i", "%acc", "%prev", BAND)
        emit("      %next = stablehlo.add %i, %step : tensor<i32>")
        emit(f"      stablehlo.return %next, {image}, {carry} : tensor<i32>, {full}, {saved}")
        emit("    }")
        image, carry = "%loop#1", "%loop#2"
    image, _ = strip("bas", "%last", image, carry, h - last, final=True)
    emit(f"    return {image} : {full}")
    emit("  }")
    (directory / "bandes.mlir").write_text("\n".join([*aliases, "module @grille_tete {", *code, *functions, "}"]) + "\n")


def inputs(directory, path, h, w, names):
    raw = np.memmap(path, "<f2", mode="r")
    require(raw.size == 73 * HEIGHT * WIDTH, "capture de la tête incomplète")
    split = 9 * HEIGHT * WIDTH
    rgb = raw[:split].reshape(1, 9, HEIGHT, WIDTH)
    skip = raw[split:].reshape(1, HEIGHT, WIDTH, 64).transpose(0, 3, 1, 2)
    y, x = (0, 0) if (h, w) == (HEIGHT, WIDTH) else (3, 5)
    result = []
    for name, view, file in zip(names, (rgb, skip), ("rgb.fp16", "skip.fp16"), strict=True):
        arr = view[:, :, y:y + h, x:x + w]
        require(np.isfinite(arr).all() and np.any(arr), f"capture invalide : {name}")
        arr.tofile(directory / file)
        result.append({"shape": list(arr.shape), "file": file, "onnx": name, "sha256": digest(directory / file)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("modele", "fixtures", "frontal", "banc", "plugin", "sortie"):
        parser.add_argument("--" + key, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--scene", required=True, choices=["960.40", "983.00"])
    parser.add_argument("--manifeste-lecteur", type=lambda s: Path(s).resolve(),
                        help=".mlir.kzir du lecteur pour vérifier nœuds, arêtes et constantes")
    parser.add_argument("--crop", action="store_true", help="127 × 145 à l'origine (5,3), comme le banc natif")
    parser.add_argument("--passes", type=int, default=64)
    parser.add_argument("--chauffe", type=int, default=16)
    args = parser.parse_args()
    require(args.passes >= 2 and args.chauffe >= 1, "nombre de passes/chauffes insuffisant")
    graph = head(args.modele, args.fixtures)
    args.sortie.mkdir(parents=True, exist_ok=False)
    h, w = (145, 127) if args.crop else (HEIGHT, WIDTH)
    path = args.fixtures / f"input-{args.scene}.f16"
    spec = {"variants": ["direct", "bandes"], "block": "02-03", "output": [1, 64, h, w],
            "model": str(args.modele), "model_sha256": digest(args.modele), "fixture": str(path),
            "fixture_sha256": digest(path), "band_height": BAND, "carry_rows": 2, "crop_xy": [5, 3] if args.crop else [0, 0],
            "inputs": inputs(args.sortie, path, h, w, graph[2:])}
    if args.manifeste_lecteur:
        stages, params, x, skip = graph
        spec["player_manifest"] = check_player(args.manifeste_lecteur, stages[0] + stages[1], params,
                                               [x, skip], [[1, 9, HEIGHT, WIDTH], [1, 64, HEIGHT, WIDTH]])
    striped(args.sortie, args.frontal, graph, h, w)
    (args.sortie / "case.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False))
    measure(args, spec, args.banc)
    ref, candidate = [np.memmap(args.sortie / (n + ".fp16"), "<u2", mode="r").reshape(spec["output"])
                      for n in spec["variants"]]
    mismatch = ref != candidate
    q = {"elements": mismatch.size, "different_fp16_bits": int(mismatch.sum()),
         "different_by_y": mismatch.sum(axis=(0, 1, 3)).tolist()}
    (args.sortie / "parite.json").write_text(json.dumps(q, indent=2) + "\n")
    require(q["different_fp16_bits"] == 0, "la sortie des convolutions diffère au bit près")


if __name__ == "__main__":
    with essai_exclusif():
        main()
