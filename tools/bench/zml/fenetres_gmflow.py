#!/usr/bin/env python3
"""Mesure le réordonnancement des projections de la première attention décalée de GMFlow.

L'entrée est la fin du bloc 0 au quart de la paire, 4 × 8 640 × 128 FP16.
Le transport des entrées et sorties FP32 de la coupe ZML conserve les 32 bits.
"""
import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from appariement_gmflow import session
from couche_span import digest
from mesure_fragment_fp32 import measure
from serie import essai_exclusif

SOURCE = "/flownet/transformer/layers.0/cross_attn_ffn_1/Add_output_0"
GEOMETRY = "/flownet/Reshape_31_output_0"
LAYER = "/flownet/transformer/layers.1/self_attn"
ATTN = LAYER + "_1/"
MASK = "/flownet/transformer_1/Where_1_output_0"
RESULT = ATTN + "Reshape_15_output_0"
B, H, W, C = 4, 72, 120, 128


def require(ok, text):
    if not ok:
        raise ValueError(text)


def load_cut(args):
    model = onnx.load(args.paire)
    require([i.name for i in model.graph.input] == ["frames"], "entrée de paire GMFSS manquante")
    for d, length in zip(model.graph.input[0].type.tensor_type.shape.dim, (1, 6, 1152, 1920), strict=True):
        require(not d.HasField("dim_value") or d.dim_value == length, "géométrie de la paire incompatible")
        d.dim_value = length
    model = onnx.shape_inference.infer_shapes(model)
    tensors = {v.name: v for v in model.graph.value_info}
    for name, dims in ((SOURCE, (B, H * W, C)), (GEOMETRY, (2, C, H, W))):
        tensor = tensors[name].type.tensor_type
        require(tensor.elem_type == TensorProto.FLOAT16, "entrée de coupe non FP16")
        for d, n in zip(tensor.shape.dim, dims, strict=True):
            require(not d.HasField("dim_value") or d.dim_value == n, "forme de coupe incompatible")
            d.dim_value = n
    scale = ATTN + "Cast_13_output_0"
    by_name = {n.name: n for n in model.graph.node}
    writer = {o: n for n in model.graph.node for o in n.output}
    initial = {i.name: i for i in model.graph.initializer}
    for key in "qkv":
        mat = by_name[LAYER + "/" + key + "_proj_1/MatMul"]
        require(mat.op_type == "MatMul" and mat.input[0] == SOURCE, "projection de tête inattendue")
        weight = mat.input[1]
        while weight not in initial:
            ref = writer[weight]
            require(ref.op_type == "Identity", "poids déplacés ou calculés")
            weight = ref.input[0]
        data = numpy_helper.to_array(initial[weight])
        require(data.shape == (C, C) and data.dtype == np.float16, "poids de projection incompatibles")
        data.tofile(args.sortie / f"{key}.f16")
    extractor = onnx.utils.Extractor(model)
    cut = extractor.extract_model([SOURCE, GEOMETRY], [RESULT, scale, MASK])
    onnx.checker.check_model(cut)
    require(all(n.op_type == "Shape" for n in cut.graph.node if GEOMETRY in n.input),
            "la deuxième entrée est réservée au calcul des formes")
    onnx.save(cut, args.sortie / "attention.onnx")
    a = np.fromfile(args.capture, "<f2").reshape(B, H*W, C)
    require(np.isfinite(a).all() and np.any(a), "capture non finie ou nulle")
    a.astype("<f4").tofile(args.sortie / "entree.f32")
    out, divisor, mask = session(cut).run(None, {SOURCE: a, GEOMETRY: np.zeros((2, C, H, W), "<f2")})
    require(out.shape == a.shape and out.dtype == np.float16 and np.isfinite(out).all(), "sortie ONNX invalide")
    require(divisor.dtype == np.float16 and divisor.item() == 11.3125, "échelle ONNX inattendue")
    rows = (np.arange(H) >= H - 9).astype(int) + (np.arange(H) >= H - 4)
    cols = (np.arange(W) >= W - 15).astype(int) + (np.arange(W) >= W - 7)
    regions = (3 * rows[:, None] + cols).reshape(8, 9, 8, 15).transpose(0, 2, 1, 3).reshape(64, 135)
    expected = np.where(regions[:, :, None] != regions[:, None, :], -100, 0)
    np.testing.assert_array_equal(mask, expected)
    mask.astype("<f2").tofile(args.sortie / "masque.f16")
    out.tofile(args.sortie / "onnx.f16")
    return out


def build(args):
    here = Path(__file__).resolve().parent
    staging = args.sdk / "kirari_fenetres_gmflow"
    staging.mkdir(exist_ok=True)
    for src in [here / "gmflow_fenetres/main.zig", here / "gmflow_fenetres/BUILD.bazel",
                here.parents[2] / "src/gpu/zml/sdk/trace.zig"]:
        dst = staging / src.name
        if not dst.is_file() or digest(dst) != digest(src):
            shutil.copyfile(src, dst)
    command = [str(args.bazel), "--max_idle_secs=120", "--output_user_root=" + str(args.cache_bazel),
               "build", "--config=release", "//kirari_fenetres_gmflow:fenetres"]
    with (args.sortie / "construction.log").open("w") as stream:
        subprocess.run(command, cwd=args.sdk, check=True, stdout=stream, stderr=subprocess.STDOUT)
    return args.sdk / "bazel-bin/kirari_fenetres_gmflow/fenetres"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("paire", "capture", "sortie", "plugin", "banc", "sdk", "bazel", "cache-bazel"):
        parser.add_argument("--" + key, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--passes", type=int, default=80)
    parser.add_argument("--chauffe", type=int, default=10)
    args = parser.parse_args()
    require(args.passes > 1 and args.chauffe > 0, "répétitions invalides")
    args.sortie.mkdir(parents=True, exist_ok=False)
    reference = load_cut(args)
    frontend = build(args)
    subprocess.run([frontend, args.sortie], check=True)
    shape = [B, H * W, C, 2]
    variants = ["direct", "partage"]
    spec = {"variants": variants, "output": shape, "inputs": [{"shape": shape, "file": "entree.f32"}],
            "precision": "FP32 encodé en deux mots FP16 sans conversion ; scores divisés par 11,3125",
            "source": str(args.paire), "source_sha256": digest(args.paire), "cut_sha256": digest(args.sortie / "attention.onnx"),
            "capture": str(args.capture), "capture_sha256": digest(args.capture)}
    measure(args, spec, {"sdk": digest(frontend)}, reference)


if __name__ == "__main__":
    with essai_exclusif():
        main()
