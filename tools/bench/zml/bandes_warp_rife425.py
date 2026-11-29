#!/usr/bin/env python3
"""Mesure le pack D1 C28 de RIFE 4.25 avec les coordonnées partagées par bandes.

Le témoin reprend le préfixe du module StableHLO tracé par le SDK sur la vidéo.
Le candidat transporte les indices XY, les deux fractions FP32 et le masque de
validité d'une bande à la suivante dans un while. Le gather garde sa fenêtre
2×2 des sept canaux. Le pack C28 est retourné en NHWC, comme à l'entrée de c0.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from couche_span import cuda_environment, digest, records
from pjrt_hlo import executable_fields, extract, fields
from serie import essai_exclusif
from span_layer.memory import inspect_memory
from warp_final_rife import SHAPE, input_pair, one, op_locations, sizes

HEIGHT, WIDTH = SHAPE[-2:]
OUTPUT = [1, HEIGHT, WIDTH, 28]
SSA = re.compile(r"%[\w]+")
TYPE = re.compile(r"tensor<([^<>]+)>")
VARIANTS = ["direct", "bandes"]


def tensor(dims, element):
    return "tensor<" + "x".join([*map(str, dims), element]) + ">"


def shape(line):
    parts = TYPE.findall(line)[-1].split("x")
    return [int(i) for i in parts[:-1]], parts[-1]


class Prefix:
    def __init__(self, path):
        lines = path.read_text().splitlines()
        self.entry = one((i for i, l in enumerate(lines) if "func.func @main(" in l), "entrée @main")
        if tensor(SHAPE, "f16") not in lines[self.entry]:
            raise ValueError("seule la forme FP16 11×768×1280 du banc est acceptée")
        suffix = op_locations(lines, "/block4/conv0/conv0.0/conv0.0.0/Conv")
        conv = one((l for l in lines if "stablehlo.convolution(" in l and l.endswith(suffix)), "c0 D1")
        if "tensor<16x28x3x3xf16>" not in conv or "stride = [2, 2]" not in conv:
            raise ValueError("la convolution D1 doit lire les 28 canaux")
        self.pack = SSA.findall(conv.partition("stablehlo.convolution(")[2])[0]
        self.end = one((i for i, l in enumerate(lines) if l.strip().startswith(self.pack + " = ")), self.pack)
        if not lines[self.end].endswith(op_locations(lines, "/Concat_5")):
            raise ValueError("l'assemblage D1 du modèle catalogue est requis")
        self.ops = {}
        for line in lines[self.entry + 1:self.end + 1]:
            if " = " in line and line.lstrip().startswith("%"):
                ssa, _, expr = line.strip().partition(" = ")
                self.ops[ssa] = expr
        expr = self.ops[self.pack]
        parts = SSA.findall(expr)
        if len(parts) != 6 or shape(expr) != ([1, 28, HEIGHT, WIDTH], "f16"):
            raise ValueError("pack couleur/attributs/t/masque/état/flot attendu")
        self.flow = parts[-1]
        warp_loc = op_locations(lines, "/GridSample_3")
        warp = [(k, v) for k, v in self.ops.items() if v.endswith(warp_loc)]
        self.gather, gather = one(((k, v) for k, v in warp if '"stablehlo.gather"' in v), "gather D1")
        if "slice_sizes = array<i64: 1, 7, 2, 2>" not in gather:
            raise ValueError("fenêtre de sept canaux et quatre voisins requise")
        self.table, index = SSA.findall(gather)
        weights = [k for k, v in warp if v.startswith("stablehlo.subtract ")
                   and shape(v) == ([2, HEIGHT, WIDTH], "f32")]
        mask = one((k for k, v in warp if v.startswith("stablehlo.and ")
                    and shape(v) == ([2, HEIGHT, WIDTH], "i1")), "masque de validité XY")
        if len(weights) != 2 or shape(self.ops[index]) != ([2, HEIGHT, WIDTH, 2], "i32"):
            raise ValueError("indices de fenêtre XY et deux fractions FP32 requis")
        self.footprint = [index, *weights, mask]
        self.table16 = one(SSA.findall(self.ops[self.table]), "conversion de la table partagée")
        if (not self.ops[self.table].startswith("stablehlo.convert ")
                or shape(self.ops[self.table16]) != ([2, 7, HEIGHT, WIDTH], "f16")):
            raise ValueError("table FP16 spatiale partagée absente")
        end = one((i for i, l in enumerate(lines) if l.strip().startswith("return ")), "sortie")
        result = tensor(OUTPUT, "f16")
        self.before = [*lines[:self.entry], lines[self.entry].split(" -> ")[0] + " -> " + result + " {",
                       *lines[self.entry + 1:self.end]]
        self.after = lines[end + 1:]

    def result(self, body, packed):
        old = tensor([1, 28, HEIGHT, WIDTH], "f16")
        out = tensor(OUTPUT, "f16")
        return "\n".join([*self.before, *body,
                          f"    %d1_physical = stablehlo.transpose {packed}, dims = [0, 2, 3, 1] : ({old}) -> {out}",
                          f"    return %d1_physical : {out}", *self.after]) + "\n"

    def direct(self):
        return self.result([f"    {self.pack} = {self.ops[self.pack]}"], self.pack)


class Band:
    """Spécialise les SSA du vrai graphe. Seule la largeur de destination devient locale."""

    def __init__(self, prefix, width, pos, label, emit, known=None):
        self.p = prefix
        self.width = width
        self.pos = pos
        self.label = label
        self.emit = emit
        self.cache = dict(known or ())

    def local(self, ssa):
        if ssa in self.cache:
            return self.cache[ssa]
        dest = f"%{self.label}_{ssa[1:]}"
        if ssa == "%arg0":
            dims, dtype = SHAPE, "f16"
            expr = ""
        else:
            expr = self.p.ops[ssa]
            dims, dtype = shape(expr)
        if ssa == self.p.table or (dims == [1, 13, HEIGHT // 2, WIDTH // 2] and dtype == "f32"
                                   and expr.startswith("stablehlo.convert ")):
            # La table d'images est globale : le flot peut sortir de la bande de destination.
            self.emit(f"{dest} = {expr}")
        elif WIDTH not in dims:
            return ssa
        elif len(dims) <= 2 or ssa in ("%arg0", self.p.flow):
            axis = dims.index(WIDTH)
            sizes = list(dims)
            sizes[axis] = self.width
            offsets = ["%d1_zero"] * len(dims)
            offsets[axis] = self.pos
            sig = ", ".join([tensor(dims, dtype), *(["tensor<i32>"] * len(dims))])
            self.emit(f"{dest} = stablehlo.dynamic_slice {ssa}, {', '.join(offsets)}, sizes = {sizes} "
                      f"{{operandSegmentSizes = array<i32: 1, {len(sizes)}>}} : ({sig}) -> {tensor(sizes, dtype)}")
        else:
            if not re.match(r'^"?stablehlo\.(add|and|broadcast_in_dim|clamp|concatenate|convert|divide|floor|'
                            r'gather|is_finite|minimum|multiply|reshape|select|slice|subtract|transpose)\b', expr):
                raise ValueError(f"{ssa} : frontière de la bande inattendue, {expr[:90]}")
            # Remapper les dimensions et limites de slice avant les noms SSA ; les constantes et les
            # tables d'indices 1D restent celles du modèle, aux colonnes absolues de la bande.
            op, _, loc = expr.partition(" loc(")
            op = re.sub(r"(?<![0-9%_])1280(?![0-9])", str(self.width), op)
            if ssa == self.p.gather:
                small = tensor([2, 7, HEIGHT, self.width], "f32")
                full = tensor([2, 7, HEIGHT, WIDTH], "f32")
                if op.count(small) != 1:
                    raise ValueError("signature du gather terminal inattendue")
                op = op.replace(small, full)
            op = SSA.sub(lambda m: self.local(m[0]), op)
            self.emit(f"{dest} = {op}" + (" loc(" + loc if loc else ""))
        self.cache[ssa] = dest
        return dest


def tiled(p, width):
    if width <= 0 or WIDTH % width or WIDTH // width < 2:
        raise ValueError("la largeur de bande doit diviser 1280 en au moins deux bandes")
    lines = []
    def emit(line):
        lines.append("    " + line)
    def inside(line):
        lines.append("      " + line)
    full_type = tensor([1, HEIGHT, WIDTH, 28], "f16")
    tile_type = tensor([1, HEIGHT, width, 28], "f16")
    nct = tensor([1, 28, HEIGHT, width], "f16")
    emit("%d1_zero = stablehlo.constant dense<0> : tensor<i32>")
    emit(f"%d1_step = stablehlo.constant dense<{width}> : tensor<i32>")
    emit(f"%d1_last = stablehlo.constant dense<{WIDTH - width}> : tensor<i32>")
    emit(f"%d1_out = stablehlo.constant dense<0.0> : {full_type}")

    def pack(band, target, out):
        data = band.local(p.pack)
        transposed = f"%{band.label}_nhwc"
        band.emit(f"{transposed} = stablehlo.transpose {data}, dims = [0, 2, 3, 1] : ({nct}) -> {tile_type}")
        band.emit(f"{out} = stablehlo.dynamic_update_slice {target}, {transposed}, "
                  f"%d1_zero, %d1_zero, {band.pos}, %d1_zero {{operandSegmentSizes = array<i32: 1, 1, 4>}} "
                  f": ({full_type}, {tile_type}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {full_type}")

    start = Band(p, width, "%d1_zero", "d1_start", emit)
    initial = ["%d1_zero", "%d1_out", *(start.local(k) for k in p.footprint)]
    carried = ["%col", "%output", "%indices", "%weight0", "%weight1", "%valid"]
    types = ["tensor<i32>", full_type,
             *(tensor([width if i == WIDTH else i for i in shape(p.ops[k])[0]], shape(p.ops[k])[1])
               for k in p.footprint)]
    signature = ", ".join(types)
    assignments = ", ".join(f"{dst} = {src}" for dst, src in zip(carried, initial, strict=True))
    emit(f"%d1_loop:6 = stablehlo.while({assignments}) : {signature}")
    emit("cond {")
    inside("%again = stablehlo.compare LT, %col, %d1_last, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>")
    inside("stablehlo.return %again : tensor<i1>")
    emit("} do {")
    inside("%nextcol = stablehlo.add %col, %d1_step : tensor<i32>")
    current = Band(p, width, "%col", "d1_current", inside, zip(p.footprint, carried[2:], strict=True))
    pack(current, "%output", "%updated")
    following = Band(p, width, "%nextcol", "d1_next", inside)
    nxt = [following.local(k) for k in p.footprint]
    inside(f"stablehlo.return %nextcol, %updated, {', '.join(nxt)} : {signature}")
    emit("}")
    tail = Band(p, width, "%d1_loop#0", "d1_tail", emit,
                zip(p.footprint, [f"%d1_loop#{i}" for i in range(2, 6)], strict=True))
    pack(tail, "%d1_loop#1", "%d1_last_pack")
    emit(f"return %d1_last_pack : {full_type}")
    return "\n".join([*p.before, *lines, *p.after]) + "\n"


def spatial_buffers(cache, width):
    """Relever les vues réellement passées aux noyaux, même dans le WhileThunk ou une séquence."""
    rows = []

    def visit(data, scope):
        thunk = dict(fields(data))
        if 7 in thunk:
            loop = dict(fields(thunk[7]))
            for tag, name in [(2, "condition"), (3, "corps")]:
                for k, child in fields(loop.get(tag, b"")):
                    if k == 1:
                        visit(child, scope + "/" + name)
        if 2 in thunk:
            for k, child in fields(thunk[2]):
                if k == 1:
                    visit(child, scope)
        if 36 not in thunk:
            return
        opname = bytes(dict(fields(thunk[1]))[1]).decode()
        for i, raw in enumerate(v for k, v in fields(thunk[36]) if k == 1):
            arg = dict(fields(raw))
            dims = sizes(arg[2])
            if HEIGHT not in dims or (WIDTH not in dims and width not in dims):
                continue
            desc = dict(fields(arg[1]))
            rows.append({"portée": scope, "noyau": opname, "argument": i, "forme": dims,
                         "allocation": desc.get(3, 0), "début": desc.get(1, 0), "octets": desc.get(2, 0)})

    for k, v in executable_fields(cache):
        if k == 13:
            visit(v, "entrée")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["module", "plugin", "banc", "sortie"]:
        parser.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--entree", type=Path)
    data.add_argument("--video", type=Path)
    parser.add_argument("--instant", type=float, default=2.0)
    parser.add_argument("--colonnes", type=int, default=160)
    parser.add_argument("--passes", type=int, default=100)
    parser.add_argument("--chauffe", type=int, default=15)
    a = parser.parse_args()
    if a.passes < 2 or a.chauffe < 1:
        parser.error("deux passes et un préchauffage au minimum")
    p = Prefix(a.module)
    programs = [p.direct(), tiled(p, a.colonnes)]
    d = a.sortie
    d.mkdir(parents=True, exist_ok=False)
    for name, program in zip(VARIANTS, programs, strict=True):
        (d / f"{name}.mlir").write_text(program)
    input_pair(a, d / "entree.fp16")
    case = {"variants": VARIANTS, "inputs": [{"shape": SHAPE, "file": "entree.fp16"}], "output": OUTPUT}
    (d / "case.json").write_text(json.dumps(case))
    env = cuda_environment(a.plugin)
    with (d / "pjrt.tsv").open("w") as log:
        subprocess.run([a.banc, "measure-fragment", a.plugin, d, str(a.passes), str(a.chauffe)], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    report = {"case": case, "largeur_bande": a.colonnes, "memory_bytes": {}, "rounds": [],
              "XLA_FLAGS": env.get("XLA_FLAGS"), "exécutables": {},
              "sha256": {str(x): digest(x) for x in
                         [a.module, a.plugin, a.banc, d / "entree.fp16", *(d / (n+".mlir") for n in VARIANTS)]}}
    records(a, (d / "pjrt.tsv").read_text(), report, VARIANTS)
    for name in VARIANTS:
        binary = one(d.glob(name + ".mlir.*.0.pjrt"), name)
        (d / f"{name}.hlo.pb").write_bytes(extract(binary))
        report["exécutables"][name] = inspect_memory(binary)
        report["exécutables"][name]["arguments_spatiaux"] = spatial_buffers(binary, a.colonnes)
    values = [np.fromfile(d / (n + ".fp16"), dtype="<f2").reshape(OUTPUT) for n in VARIANTS]
    if not all(np.isfinite(v).all() for v in values) or not np.any(values[0]):
        raise ValueError("activation D1 non finie ou nulle")
    diff = values[0].view("<u2") != values[1].view("<u2")
    report["mots_fp16_différents_par_canal"] = diff.sum(axis=(0, 1, 2)).tolist()
    report["mots_fp16_différents_aux_coutures"] = int(diff[:, :, a.colonnes - 1:-1:a.colonnes].sum()
                                                  + diff[:, :, a.colonnes::a.colonnes].sum())
    (d / "rapport.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(d / "rapport.json")
    if diff.any():
        raise SystemExit("Le pack FP16 diffère : vérifier les plans amont et les coutures avant toute intégration.")


if __name__ == "__main__":
    with essai_exclusif():
        main()
