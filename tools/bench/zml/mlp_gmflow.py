#!/usr/bin/env python3
"""Extrait le MLP du premier bloc au quart du StableHLO de la paire et le compare par bandes de jetons.

Le corps de la bande reprend les deux contractions, la GELU, la normalisation et le résiduel du
lecteur. Les deux bras reçoivent les mêmes activations FP32 reconstituées après capture FP16.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from couche_span import digest
from mesure_fragment_fp32 import measure
from serie import essai_exclusif

PREFIX = "/flownet/transformer/layers.0/"
SOURCE = PREFIX + "self_attn_1/Add"
MESSAGE = PREFIX + "cross_attn_ffn/norm1_1/LayerNormalization"
RESULT = PREFIX + "cross_attn_ffn_1/Add"
SHAPE = "tensor<4x8640x128xf32>"
PACKED = "tensor<4x8640x128x2xf16>"
KEY = re.compile(r'^    (%v\d+) = "stablehlo\.(\w+)"\(([^)]*)\)')
LOCATION = re.compile(r' loc\("([^"]+)"\)\s*$')
TOKEN = re.compile(r'%v\d+\b')


@dataclass
class Operation:
    op: str
    args: tuple
    text: str
    shape: str
    name: str


def operations(path):
    result = {}
    with path.open() as stream:
        for line in stream:
            m = KEY.match(line)
            if not m:
                continue
            if line.rstrip().endswith("({"):
                while not (end := next(stream)).startswith("    })"):
                    line += end
                line += end
            last = line.rstrip().splitlines()[-1]
            location = LOCATION.search(last)
            shape = last.rsplit(" -> ", 1)[-1].partition(" loc(")[0]
            args = tuple(TOKEN.findall(m[3]))
            result[m[1]] = Operation(m[2], args, line, shape, location[1] if location else "")
    return result


def subgraph(ops):
    def last(name):
        ids = [id for id, op in ops.items() if op.name == name and op.shape == SHAPE]
        if not ids:
            raise ValueError(f"{name} absent ou de forme différente")
        return ids[-1]

    x, msg, out = map(last, (SOURCE, MESSAGE, RESULT))
    want, stack = set(), [out]
    while stack:
        id = stack.pop()
        if id in want or id in (x, msg):
            continue
        want.add(id)
        stack.extend(ops[id].args)
    keep = {id: op for id, op in ops.items() if id in want}
    spans = set((x, msg))
    for id, op in keep.items():
        on_rows = op.shape.startswith("tensor<4x8640x")
        if on_rows and op.op == "constant":
            raise ValueError("un littéral de carte complète devrait être tranché")
        if on_rows or any(a in spans for a in op.args):
            spans.add(id)
    if out not in spans:
        raise ValueError("sortie dissociée du calcul par jeton")
    dots = [op for op in keep.values() if op.op == "dot_general"]
    if [op.shape for op in dots] != ["tensor<4x8640x1024xf32>", SHAPE]:
        raise ValueError("MLP FP32 256 → 1024 → 128 requis")
    if any("lhs_contracting_dimensions = [2]" not in op.text or "rhs_contracting_dimensions = [1]" not in op.text
           for op in dots):
        raise ValueError("axes de contraction inattendus")
    for op in keep.values():
        if op.op == "reduce" and "dimensions = array<i64: 2>" not in op.text:
            raise ValueError("la bande couperait un axe réduit")
    kinds = Counter(op.op for op in keep.values())
    if kinds["reduce"] != 2 or not (kinds["exponential"] == kinds["abs"] == 1) or kinds["concatenate"] != 1:
        raise ValueError(f"GELU, LayerNorm ou concaténation non reconnues : {kinds}")
    return keep, spans, x, msg, out


def render(sub, tiled, band, packed=True):
    keep, spans, x, msg, out = sub
    if packed:
        lines = [f'module @gmflow_mlp {{\n  func.func @main(%x: {PACKED}, %m: {PACKED}) -> {PACKED} {{\n']
        for id, var in ((x, "%x"), (msg, "%m")):
            lines.append(f'    {id} = "stablehlo.bitcast_convert"({var}) : ({PACKED}) -> {SHAPE}\n')
    else:
        lines = [f'  func.func private @mlp_quart({x}: {SHAPE}, {msg}: {SHAPE}) -> {SHAPE} {{\n']
    if tiled:
        lines.extend(op.text for id, op in keep.items() if id not in spans)
        lines.extend([
            '    %zero = stablehlo.constant dense<0> : tensor<i32>\n',
            f'    %limit = stablehlo.constant dense<8640> : tensor<i32>\n',
            f'    %step = stablehlo.constant dense<{band}> : tensor<i32>\n',
            '    %z = stablehlo.constant dense<0.0> : tensor<f32>\n',
            f'    %empty = stablehlo.broadcast_in_dim %z, dims = [] : (tensor<f32>) -> {SHAPE}\n',
            f'    %loop:2 = stablehlo.while(%i = %zero, %image = %empty) : tensor<i32>, {SHAPE}\n',
            '    cond {\n      %more = stablehlo.compare LT, %i, %limit, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>\n',
            '      stablehlo.return %more : tensor<i1>\n    } do {\n',
        ])
        band_shape = SHAPE.replace("4x8640", f"4x{band}")
        for id, name in ((x, "%bx"), (msg, "%bm")):
            lines.append(f'      {name} = "stablehlo.dynamic_slice"({id}, %zero, %i, %zero) '
                         f'{{slice_sizes = array<i64: 4, {band}, 128>}} : ({SHAPE}, tensor<i32>, tensor<i32>, tensor<i32>) -> {band_shape}\n')
        alias = {x: "%bx", msg: "%bm"}
        for id, op in keep.items():
            if id in spans:
                text = TOKEN.sub(lambda m: alias.get(m[0], m[0]), op.text)
                lines.append(text.replace("tensor<4x8640x", f"tensor<4x{band}x").replace("tensor<4x8640xf32>", f"tensor<4x{band}xf32>"))
        lines.append(f'      %updated = "stablehlo.dynamic_update_slice"(%image, {out}, %zero, %i, %zero) : '
                     f'({SHAPE}, {band_shape}, tensor<i32>, tensor<i32>, tensor<i32>) -> {SHAPE}\n')
        lines.extend(['      %next = stablehlo.add %i, %step : tensor<i32>\n',
                      f'      stablehlo.return %next, %updated : tensor<i32>, {SHAPE}\n    }}\n'])
        out = "%loop#1"
    else:
        lines.extend(op.text for op in keep.values())
    if packed:
        lines.extend([f'    %result = "stablehlo.bitcast_convert"({out}) : ({SHAPE}) -> {PACKED}\n',
                      f'    return %result : {PACKED}\n  }}\n}}\n'])
    else:
        lines.append(f'    return {out} : {SHAPE}\n  }}\n')
    return ''.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("module", "captures", "sortie", "plugin", "banc"):
        parser.add_argument("--" + key, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--jetons", type=int, choices=(540, 576, 2160), default=540,
                        help="nombre de jetons par image de lot et par bande, diviseur de 8 640")
    parser.add_argument("--passes", type=int, default=80)
    parser.add_argument("--chauffe", type=int, default=24)
    args = parser.parse_args()
    if args.passes < 2 or args.chauffe < 1:
        parser.error("répétitions et chauffe positives requises")
    sub = subgraph(operations(args.module))
    args.sortie.mkdir(parents=True, exist_ok=False)
    variants = ["direct", "bandes"]
    for name in variants:
        (args.sortie / f"{name}.mlir").write_text(render(sub, name == "bandes", args.jetons))
    shape = [4, 8640, 128, 2]
    specs = []
    for file, label in (("b0-self.f16", SOURCE), ("b0-cross.f16", MESSAGE)):
        path = args.captures / file
        values = np.fromfile(path, "<f2").reshape(shape[:-1])
        if not np.isfinite(values).all() or not np.any(values):
            raise ValueError(f"capture invalide : {file}")
        target = args.sortie / (path.stem + ".f32")
        values.astype("<f4").tofile(target)
        specs.append({"shape": shape, "file": target.name, "onnx": label, "capture_sha256": digest(path)})
    spec = {"variants": variants, "output": shape, "inputs": specs, "source": str(args.module),
            "source_sha256": digest(args.module), "jetons_par_bande": 4 * args.jetons, "bandes": 8640 // args.jetons,
            "resultat_onnx": RESULT}
    measure(args, spec, {})


if __name__ == "__main__":
    with essai_exclusif():
        main()
