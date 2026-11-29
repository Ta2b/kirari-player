"""Isole conv_cat dans un réseau Balanced dont les huit portes sont déjà fusionnées.

Le graphe SDK exprime la projection par bandes de 30 lignes. Le candidat charge les
quatre cartes NHWC dans la région GEMM au long de la dimension contractée. XLA choisit
ses tuiles. Les mêmes projections 1×1 et les mêmes biais sont appliqués à chaque pixel.
"""
import argparse
from pathlib import Path
import re
from porte_region import annotated, BALANCED, require

NAME = "Kirari_SPAN_Balanced_projection"
IMAGE = "tensor<1x540x960x64xf16>"
FLAT = "tensor<518400x64xf16>"
ALL_CHANNELS = "tensor<518400x256xf16>"
MATRIX = "tensor<64x256xf16>"
FILTER = "tensor<64x1x1x256xf16>"
BIAS = "tensor<64xf16>"


def replace_projection(text):
    require("module @kirari_span_balanced_gate8 {" in text and text.count('"mhlo.fusion"') == 8,
            "le réseau source doit déjà contenir les huit portes Balanced")
    # Les noms SSA explicites tolèrent le remplacement d'une boucle à deux résultats par un seul.
    text = re.sub(r'%(\d+)', r'%v\1', text)
    match = re.search(r'^    (%v\d+):2 = stablehlo\.while\(.*?^    } loc\([^\n]*\)$', text, re.M | re.S)
    require(match and text.count('stablehlo.while(') == 1, 'boucle unique de projection attendue')
    loop = match[0]
    slices = re.findall(r'(%v\d+) = stablehlo\.dynamic_slice (%v\d+), [^\n]*sizes = \[1, 30, 960, 64\]', loop)
    parts = dict(re.findall(r'(%v\d+) = stablehlo\.reshape (%v\d+) : \(tensor<1x30x960x64xf16>\) -> tensor<1x30x960x64xf16>', loop))
    cat = re.search(r'(%v\d+) = stablehlo\.concatenate ([%, v0-9]+), dim = 3', loop)
    require(len(slices) == 4 and len(parts) == 4 and cat, "quatre vues de 64 canaux attendues")
    sources = [dict(slices)[parts[t]] for t in cat[2].split(', ')]
    conv = re.search(r'(%v\d+) = stablehlo\.convolution\(' + cat[1] + r', (%v\d+)\) .*', loop)
    require(conv and FILTER in conv[0] and 'pad = [[0, 0], [0, 0]]' in conv[0], 'projection 1×1 attendue')
    bias = re.search(r'(%v\d+) = stablehlo\.broadcast_in_dim (%v\d+), dims = \[3\] : \(' + BIAS + r'\)', loop)
    require(bias and f'stablehlo.add {conv[1]}, {bias[1]}' in loop, 'biais de la projection absent')
    types = [FLAT]*4 + [MATRIX, BIAS]
    values = [f'%view{k}' for k in range(4)] + ['%projection_w', bias[2]]
    params = [f'%input{k}' for k in range(4)] + ['%weights', '%bias']
    declaration = ', '.join(f'{name}: {ty}' for name, ty in zip(params, types, strict=True))
    ops = [f'%view{k} = stablehlo.reshape {v} : ({IMAGE}) -> {FLAT}' for k, v in enumerate(sources)]
    ops += [
        f'%projection_w = stablehlo.reshape {conv[2]} : ({FILTER}) -> {MATRIX}',
        f'%projection = "mhlo.fusion"({", ".join(values)}) ({{',
        '  ^bb0(' + declaration + '):',
        f'    %vectors = stablehlo.concatenate {", ".join(params[:4])}, dim = 1 : ({", ".join(types[:4])}) -> {ALL_CHANNELS}',
        f'    %dot = stablehlo.dot_general %vectors, %weights, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : ({ALL_CHANNELS}, {MATRIX}) -> {FLAT}',
        f'    %offset = stablehlo.broadcast_in_dim %bias, dims = [1] : ({BIAS}) -> {FLAT}',
        f'    %out = stablehlo.add %dot, %offset : {FLAT}',
        f'    "mhlo.return"(%out) : ({FLAT}) -> ()',
        f'}}) {{fusion_kind = #mhlo<fusion_kind kCustom>}} : ({", ".join(types)}) -> {FLAT} loc("{NAME}")',
        f'%result = stablehlo.reshape %projection : ({FLAT}) -> {IMAGE}',
    ]
    tail = text[match.end():]
    require(tail.count(match[1] + '#1') == 1 and match[1] + '#0' not in tail, 'consommateur inattendu')
    return text[:match.start()] + '\n'.join('    ' + op for op in ops) + tail.replace(match[1] + '#1','%result')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('region_mlir', type=Path)
    parser.add_argument('hlo', type=Path)
    args = parser.parse_args()
    from jaxlib import _jax
    text = replace_projection(args.source.read_text())
    args.region_mlir.write_text(text)
    comp = _jax.mlir.mlir_module_to_xla_computation(text, False, False)
    names = [BALANCED.name(n) for n in range(1, 9)] + [NAME]
    args.hlo.write_bytes(annotated(comp.as_serialized_hlo_module_proto(), names))


if __name__ == '__main__':
    main()
