"""Construit F(2,3) vertical sur une bande de 536 lignes intérieures de C1 du premier bloc Balanced.

Chaque phase lit trois colonnes de quatre lignes via des vues. La fusion contient le
produit matriciel et ses transformées, ou seulement la transformée d'entrée si l'axe
de lot empêche XLA de distribuer les deux lignes de sortie sur une même grille.
"""
from pathlib import Path
import argparse
import re

import numpy as np

from porte_region import annotated, require

NAME = "Kirari_SPAN_Balanced_C1_F23"
ROWS, PIXELS = 268, 960
M = ROWS * PIXELS


def tensor(*dims):
    return "tensor<" + "x".join(map(str, (*dims, "f16"))) + ">"


def reshape(output, value, source, target):
    return f"{output} = stablehlo.reshape {value} : ({source}) -> {target}"


def concatenate(output, values, axis, source, target):
    types = ", ".join([source] * len(values))
    return f'{output} = stablehlo.concatenate {", ".join(values)}, dim = {axis} : ({types}) -> {target}'


def weights(source):
    raw = re.search(r'dense<"0x([A-Fa-f0-9]+)"> : tensor<64x3x3x64xf16>', source)
    require(raw is not None, "filtre OHWI FP16 de C1 absent")
    g = np.frombuffer(bytes.fromhex(raw[1]), "<f2").reshape(64, 3, 3, 64).astype(np.float32)
    top, mid, bottom = g.transpose(1, 0, 2, 3)
    return np.stack([top, (top + bottom + mid) * .5, (top + bottom - mid) * .5, bottom]).astype("<f2")


def inputs():
    image = tensor(518400, 64)
    linear, paired = tensor(ROWS * 1920, 64), tensor(ROWS, 1920, 64)
    part, flat = tensor(ROWS, PIXELS, 64), tensor(M, 64)
    ops = []
    for y in range(4):
        for x in range(3):
            start = y * 960 + x
            ops += [f"%range{y}{x} = stablehlo.slice %image [{start}:{start + ROWS * 1920}, 0:64] : ({image}) -> {linear}",
                    reshape(f"%pairs{y}{x}", f"%range{y}{x}", linear, paired),
                    f"%slice{y}{x} = stablehlo.slice %pairs{y}{x} [0:{ROWS}, 0:{PIXELS}, 0:64] : ({paired}) -> {part}",
                    reshape(f"%line{y}{x}", f"%slice{y}{x}", part, flat)]
    phases = [(0, "subtract", 2), (1, "add", 2), (2, "subtract", 1), (1, "subtract", 3)]
    for q, (a, operation, b) in enumerate(phases):
        names = [f"%d{q}{x}" for x in range(3)]
        for x, name in enumerate(names):
            ops.append(f"{name} = stablehlo.{operation} %line{a}{x}, %line{b}{x} : {flat}")
        joined = tensor(M, 192)
        ops += [concatenate(f"%phase{q}", names, 1, flat, joined),
                reshape(f"%batch{q}", f"%phase{q}", joined, tensor(1, M, 192))]
    ops.append(concatenate("%phases", [f"%batch{i}" for i in range(4)], 0, tensor(1, M, 192), tensor(4, M, 192)))
    return ops


def outputs():
    batch, lane = tensor(4, M, 64), tensor(1, M, 64)
    flat, part = tensor(M, 64), tensor(ROWS, 1, PIXELS, 64)
    ops = []
    for q in range(4):
        ops += [f"%m{q} = stablehlo.slice %products [{q}:{q + 1}, 0:{M}, 0:64] : ({batch}) -> {lane}",
                reshape(f"%v{q}", f"%m{q}", lane, flat)]
    ops += [f"%even = stablehlo.add %v0, %v1 : {flat}", f"%a = stablehlo.add %even, %v2 : {flat}",
            f"%odd = stablehlo.subtract %v1, %v2 : {flat}", f"%b = stablehlo.subtract %odd, %v3 : {flat}",
            reshape("%line_a", "%a", flat, part), reshape("%line_b", "%b", flat, part)]
    final = tensor(ROWS, 2, PIXELS, 64)
    ops += [concatenate("%z", ["%line_a", "%line_b"], 1, part, final),
            f"%bi = stablehlo.broadcast_in_dim %bias, dims = [3] : ({tensor(64)}) -> {final}",
            f"%sum = stablehlo.add %z, %bi : {final}", "%zero = stablehlo.constant dense<0.0> : tensor<f16>",
            f"%zeros = stablehlo.broadcast_in_dim %zero, dims = [] : (tensor<f16>) -> {final}",
            f"%relu = stablehlo.maximum %zeros, %sum : {final}"]
    return ops


def module(source, include_output):
    head, tail = source.split("    %1 = stablehlo.convolution")
    require("pad = [[1, 1], [1, 1]]" in tail and tail.count("stablehlo.maximum") == 1, "C1 biais/ReLU requis")
    final, batch = tensor(ROWS, 2, PIXELS, 64), tensor(4, M, 64)
    shape_w = tensor(4, 64, 192)
    head = head.replace("module @kirari_span_layer_direct", "module @kirari_span_c1_winograd_region")
    head = head.replace(f" -> {tensor(1, 540, 960, 64)} {{", f" -> {final} {{")
    hex_w = weights(head).tobytes().hex().upper()
    head = re.sub(r'^    %cst_0 = .*$', f'    %w = stablehlo.constant dense<"0x{hex_w}"> : {shape_w}', head, flags=re.M)
    params = [("%image", tensor(518400, 64), "%input"), ("%weights", shape_w, "%w")]
    if include_output:
        params.append(("%bias", tensor(64), "%0"))
    types = ", ".join(t for _, t, _ in params)
    args = ", ".join(v for _, _, v in params)
    block = ", ".join(f"{n}: {t}" for n, t, _ in params)
    result_type = final if include_output else batch
    op = "%relu" if include_output else "%products"
    body = inputs() + [
        "%products = stablehlo.dot_general %phases, %weights, batching_dims = [0] x [0], "
        f"contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : ({tensor(4, M, 192)}, {shape_w}) -> {batch}"]
    if include_output:
        body += outputs()
    body.append(f'"mhlo.return"({op}) : ({result_type}) -> ()')
    lines = [reshape("%input", "%arg0", tensor(1, 540, 960, 64), tensor(518400, 64)),
             f'%result = "mhlo.fusion"({args}) ({{', f"^bb0({block}):", *["  " + s for s in body],
             f'}}) {{fusion_kind = #mhlo<fusion_kind kCustom>}} : ({types}) -> {result_type} loc("{NAME}")']
    if not include_output:
        lines += [s.replace("%products", "%result").replace("%bias,", "%0,") for s in outputs()]
    lines.append(f"return {'%result' if include_output else '%relu'} : {final}")
    return head + "\n".join("    " + op for op in lines) + tail[tail.index("\n  }"):]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("mlir", type=Path)
    parser.add_argument("hlo", type=Path)
    parser.add_argument("--sortie-separee", action="store_true")
    args = parser.parse_args()
    from jaxlib import _jax
    text = module(args.source.read_text(), not args.sortie_separee)
    args.mlir.write_text(text)
    computation = _jax.mlir.mlir_module_to_xla_computation(text, False, False)
    args.hlo.write_bytes(annotated(computation.as_serialized_hlo_module_proto(), [NAME]))


if __name__ == "__main__":
    main()
