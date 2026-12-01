#!/usr/bin/env python3
"""Inventaire des convolutions Union, calculé sur les ONNX existants sans en écrire une copie."""

import argparse
import collections
import hashlib
import json
from pathlib import Path

import onnx


BRANCHES = {"flownet": "GMFlow", "feat_ext": "FeatureNet", "metricnet": "MetricNet",
            "ifnet": "IFNet", "fusionnet": "GridNet"}
OPS = {"Conv", "ConvTranspose"}
ROUTES = {
    "kirari_glsl": "abaissement ONNX existant ou noyau GLSL de la recette",
    "slang": "réécriture shader de la même recette et compilation SPIR-V",
    "cubecl": "réécriture CubeCL de la même recette et compilation SPIR-V",
    "cuda_graph_recipe": "rejouer une recette de dépendances, garder l'arithmétique explicitement décrite",
    "mlir_gpu_spirv": "abaisser une recette de convolution écrite en MLIR vers SPIR-V",
    "syclomatic_dpcpp": "essai de migration de la TU CUDA qui instancie réellement la convolution",
    "syclomatic_adaptivecpp_vulkan": "migration source, extraction du shader et contrôle de l'ABI des vues",
    "adaptivecpp_pcuda_vulkan": "compilation CUDA source avec le frontend PCUDA, vérifier asm et ABI",
    "polygeist": "frontend CUDA→MLIR sur la TU CUDA réelle, puis abaissement GPU→SPIR-V",
    "triton_vulkan": "écrire et abaisser une convolution TTIR équivalente",
    "crosstl": "essai de traduction de la TU CUDA réelle ou de sa fermeture minimale",
    "hipify_rocwmma": "traduire la TU, substituer les primitives MMA, puis vérifier sur AMD",
    "slang_rhi": "exécuter le shader Slang qualifié avec des vues Vulkan natives",
    "arm_vgf": "compiler le graphe neuronal vers VGF avec Conv/ConvTranspose exacts",
    "luisacompute": "réécrire la recette dans le DSL et mesurer son intégration",
    "ncnn": "importer le graphe ONNX complet et tracer le dispatch par nœud",
    "mnn": "importer le graphe ONNX complet et tracer le dispatch par nœud",
    "iree": "importer puis abaisser le graphe ONNX et tracer les dispatchs",
    "burn_wgpu": "importer le graphe ONNX et tracer les dispatchs WGPU",
    "tvm": "importer le graphe ONNX et contrôler la cible Vulkan effective",
}
CONTRACTS = {
    "GMFlow": "TensorRT flot extrait, ou CUDA expérimental soumis à la garde; squelette CUDA NHWC FP16/"
              "sommes FP32; agrandissement convexe qualifié séparément; tactique TensorRT à lire dans Inspector",
    "FeatureNet": "CUDA natif après essai de paire; FP16, interne NHWC, sorties planaires; deux appels dont "
                  "le côté A peut être repris; 6 poids partagés; entier TensorRT en repli",
    "MetricNet": "CUDA natif après essai de paire; entrée 14 plans FP16, interne NHWC, sorties métriques "
                 "planaires FP16; entier TensorRT en repli",
    "IFNet": "CUDA natif ou morceau TensorRT après essai; somme native par morceau/corps/tête; "
              "fusion entière TensorRT en repli",
    "GridNet": "CUDA natif après essai de fusion; activations internes NHWC avec padding 16, variantes "
               "d'entrées splattées C8 et d'écriture directe; somme par ligne/queue et corps/tête; repli TensorRT",
}


def dtype(value):
    return onnx.TensorProto.DataType.Name(value)


def specialize(graph, width, height):
    variables = {symbol + suffix: size // scale for symbol, size in (("W", width), ("H", height))
                 for suffix, scale in (("", 1), ("/2", 2), ("/4", 4), ("/8", 8))}
    for info in (*graph.input, *graph.output, *graph.value_info):
        for dim in info.type.tensor_type.shape.dim:
            if dim.dim_param in variables:
                dim.dim_value = variables[dim.dim_param]


def tensor(info):
    typ = info.type.tensor_type
    return {"dtype": dtype(typ.elem_type),
            "shape": [dim.dim_value if dim.HasField("dim_value") else None for dim in typ.shape.dim]}


def resolved(shape, expected, node):
    if len(shape) != len(expected) or any(x is not None and x != y for x, y in zip(shape, expected)):
        raise ValueError(f"{node}: forme inférée {shape} contredit {expected}")
    return expected


def constant(name, weights, producers, types):
    origin = name
    while origin not in weights and producers[origin].op_type == "Cast":
        origin = producers[origin].input[0]
    initializer = weights[origin]
    return initializer, {"name": name, "dtype": types[name]["dtype"] if name != origin else dtype(initializer.data_type),
                         "initializer": origin, "initializer_dtype": dtype(initializer.data_type),
                         "shape": list(initializer.dims)}


def native_piece(branch, node, shape):
    if branch == "GMFlow":
        if "/upsampler/" in node:
            return {"piece": "agrandissement_convexe", "layout": "NHWC FP16 interne", "sums": ["FP32"]}
        return {"piece": "backbone", "layout": "NHWC FP16 interne", "sums": ["FP32"]}
    if branch == "FeatureNet":
        return {"piece": node.split("/")[2], "head": ".3" in node,
                "sums": ["FP16", "mixed", "FP32"], "cold_reader_sums": "FP16"}
    if branch == "MetricNet":
        head = "/metric_out/" in node
        return {"piece": "metric", "head": head, "sums": ["FP16", "mixed", "FP32"],
                "cold_reader_sums": "FP32" if head else "FP16"}
    if branch == "IFNet":
        return {"piece": node.split("/")[2], "layout": "NHWC FP16 interne",
                "sums": ["FP16", "mixed", "FP32"]}
    return {"piece": "queue" if "/residual_model_tail/" in node else {64: "ligne0", 128: "ligne1", 192: "ligne2"}[shape[1]],
            "head": "/conv_last/" in node, "sums": ["FP16", "mixed", "FP32"]}


def geometry(node, weights, data, result, trident):
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    groups = attrs.get("group", 1)
    kernel = attrs.get("kernel_shape", list(weights.dims[2:]))
    strides = attrs.get("strides", [1, 1])
    dilations = attrs.get("dilations", [1, 1])
    pads = attrs.get("pads", [0, 0, 0, 0])
    output_padding = attrs.get("output_padding", [0, 0])
    auto_pad = attrs.get("auto_pad", b"NOTSET").decode()
    transposed = node.op_type == "ConvTranspose"
    if auto_pad != "NOTSET" or "output_shape" in attrs or len(weights.dims) != 4:
        raise ValueError(f"{node.name}: variante géométrique hors inventaire")
    cin, cout = (weights.dims[0], weights.dims[1] * groups) if transposed else (
        weights.dims[1] * groups, weights.dims[0])
    n, _, h, w = data["shape"]
    evidence = "inférence ONNX; canaux et sortie recoupés par le poids et les attributs"
    if "/upsampler/" in node.name:
        n, _, h, w = trident
        evidence = "grille 1/4 issue du premier trident; gmflow_pair_flow_net.cpp: GmflowConvexNet(g_.h(2), g_.w(2))"
    if None in (n, h, w):
        raise ValueError(f"{node.name}: dimensions d'entrée inconnues")
    out_hw = []
    for axis, extent in enumerate((h, w)):
        receptive = dilations[axis] * (kernel[axis] - 1) + 1
        padding = pads[axis] + pads[axis + 2]
        out_hw.append((extent - 1) * strides[axis] - padding + receptive + output_padding[axis] if transposed
                      else (extent + padding - receptive) // strides[axis] + 1)
    data["shape"] = resolved(data["shape"], [n, cin, h, w], node.name)
    result["shape"] = resolved(result["shape"], [n, cout, *out_hw], node.name)
    lowering = ("gather_transpose_par_phase" if transposed else
                "pointwise" if kernel == [1, 1] else "gather_conv_strided" if strides != [1, 1] else "gather_conv")
    return {"group": groups, "kernel": kernel, "strides": strides, "dilations": dilations, "pads": pads,
            "auto_pad": auto_pad, "output_padding": output_padding, "lowering": lowering, "evidence": evidence}


def graph_inventory(variant, path, width, height):
    model = onnx.load(path, load_external_data=False)
    specialize(model.graph, width, height)
    graph = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True, data_prop=True).graph
    types = {v.name: tensor(v) for v in (*graph.input, *graph.output, *graph.value_info)}
    weights = {v.name: v for v in graph.initializer}
    names = {node.name: node for node in graph.node}
    producers = {output: node for node in graph.node for output in node.output}
    users = collections.defaultdict(list)
    for node in graph.node:
        for value in node.input:
            users[value].append([node.name, node.op_type])
    trident = names.get("/flownet/backbone/trident_conv/Conv")
    base_grid = types[trident.output[0]]["shape"] if trident else None
    rows = []
    seen_feature = collections.Counter()
    for index, node in enumerate(graph.node):
        if node.op_type not in OPS:
            if node.op_type in {"ConvInteger", "QLinearConv"}:
                raise ValueError(f"{node.name}: convolution quantifiée non couverte")
            continue
        branch = BRANCHES[node.name.split("/")[1]]
        weight, weight_info = constant(node.input[1], weights, producers, types)
        data, result = types[node.input[0]].copy(), types[node.output[0]].copy()
        geom = geometry(node, weight, data, result, base_grid)
        side = None
        if branch == "FeatureNet":
            side = seen_feature[weight.name]
            seen_feature[weight.name] += 1
        bias = constant(node.input[2], weights, producers, types)[1] if len(node.input) == 3 else None
        rows.append({"id": variant + node.name, "node": node.name, "index": index, "branch": branch,
                     "op": node.op_type, "side": side, "input": {"name": node.input[0], **data},
                     "output": {"name": node.output[0], **result}, "consumers": users[node.output[0]],
                     "weight": {**weight_info, "layout": "IOHW" if node.op_type == "ConvTranspose" else "OIHW"},
                     "bias": bias, "geometry": geom, "native_contract": branch,
                     "native_piece": native_piece(branch, node.name, result["shape"]), "route_status": "non_tente"})
    if len({r["node"] for r in rows}) != len(rows):
        raise ValueError(f"{variant}: noms de nœuds non uniques")
    with path.open("rb") as file:
        fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
    return {"variant": variant, "path": str(path), "sha256": fingerprint,
            "opsets": {op.domain or "ai.onnx": op.version for op in model.opset_import},
            "inputs": {v.name: types[v.name] for v in graph.input}, "outputs": {v.name: types[v.name] for v in graph.output},
            "counts": dict(collections.Counter(r["branch"] for r in rows)), "conv": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pair-full", "pair-half", "fusion", "flow-cut", "ifnet-cut", "flow-xy-fp32", "m3-decision", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1152)
    args = parser.parse_args()
    expected = {
        "pair_full": {"GMFlow": 20, "FeatureNet": 12, "MetricNet": 5},
        "pair_half": {"GMFlow": 20, "FeatureNet": 12, "MetricNet": 5},
        "fusion": {"IFNet": 44, "GridNet": 45}, "flow_cut": {"GMFlow": 20},
        "ifnet_cut": {"IFNet": 44}, "flow_xy_fp32": {"GMFlow": 20},
    }
    graphs = {variant: graph_inventory(variant, getattr(args, variant), args.width, args.height) for variant in expected}
    for variant, counts in expected.items():
        if graphs[variant]["counts"] != counts:
            raise ValueError(f"{variant}: inventaire incomplet, attendu {counts}")
    size = [args.height, args.width]
    for variant in ("pair_full", "pair_half", "flow_cut", "flow_xy_fp32"):
        if graphs[variant]["inputs"]["frames"]["shape"][-2:] != size:
            raise ValueError(f"{variant}: la forme frames n'est pas {size}")
    if graphs["fusion"]["outputs"]["out"]["shape"][-2:] != size:
        raise ValueError(f"fusion: la forme out n'est pas {size}")
    matches = {"flow_cut": "pair_half", "ifnet_cut": "fusion", "flow_xy_fp32": "flow_cut"}
    for variant, origin in matches.items():
        original_nodes = {r["node"]: r for r in graphs[origin]["conv"]}
        for row in graphs[variant]["conv"]:
            source = original_nodes[row["node"]]
            if row["geometry"] != source["geometry"] or row["input"]["shape"] != source["input"]["shape"]:
                raise ValueError(f"{variant}: convolution différente à {row['node']}")
            row["origin_id"] = source["id"]
    m3 = json.loads(args.m3_decision.read_text())
    if m3["model_sha"] != graphs["flow_xy_fp32"]["sha256"]:
        raise ValueError("le reçu M3 ne correspond pas au graphe candidat")
    result = {"work_size": [args.width, args.height], "onnx_version": onnx.__version__, "source_commit": "fb6b1b58",
              "activation_layout": "NCHW logique ONNX; l'Inspector ou le plan natif doit prouver le format physique",
              "status_semantics": {"non_tente": "statut de ce nœud pour chaque identifiant de route_table"},
              "cold_reader_trace": "build/chantier-nvidia/upgrade-11.5-20261130/gmfss-gridfast-reader-v1/cold.log",
              "flow_xy_fp32_admission": {"status": "refuse_m3", "decision": str(args.m3_decision), **m3},
              "route_table": ROUTES, "native_contracts": CONTRACTS, "graphs": graphs}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for variant, graph in graphs.items():
        print(variant, len(graph["conv"]), graph["counts"])


if __name__ == "__main__":
    main()
