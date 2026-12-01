#!/usr/bin/env python3
"""Inventorie chaque Conv/ConvTranspose des manifestes exacts et leurs dimensions ONNX."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import subprocess

import onnx

from prepare import HERE, RC11, ROOT, SCRATCH, UPGRADE, digest

TRANSFER = HERE.parents[1]
TFIX_IMPORT = TRANSFER / "tfix_portable_import.py"
PROFILE = ROOT / "build/chantier-nvidia/lot2-drba-reprise-20261128/profil/.cache/kirari/modeles"
DRBA4K = UPGRADE / "hardware-certified-isolated/tmp/kirari-drba-fused-test"
CUDA = RC11 / "src/gpu/cuda/backend"
VULKAN_INFO = UPGRADE / "build/src/gpu/vulkan/backend/kirari_onnx_info"
CONV = {"Conv", "ConvTranspose"}


def specs():
    module = importlib.util.spec_from_file_location("tfix_portable_import", TFIX_IMPORT)
    assert module is not None and module.loader is not None
    tfix = importlib.util.module_from_spec(module)
    spec_module = module.loader
    spec_module.exec_module(tfix)
    for level in (1, 2, 3):
        for source_sha, piece, sha in tfix.manifests(level):
            yield f"tfix-s{level}-half-1080", piece.stem.rsplit("-", 1)[1], piece, sha, source_sha

    drba_routes = [
        ("drba-v2-lite-1088x1920", PROFILE, "distil_drba_v2_lite-fusion2-1088x1920-*.drbafused"),
        ("drba-v2-lite-s05-2176x3840", DRBA4K, "distil_drba_v2_lite_s05-fusion2-2176x3840-*.drbafused"),
    ]
    models = UPGRADE / "cert-exact-stage/stage/models/rife"
    for model_key, folder, pattern in drba_routes:
        manifest, = folder.glob(pattern)
        suffix = manifest.stem.split("-")[-1]
        source, = [p for p in models.glob("distil_drba_v2_lite*.onnx") if digest(p).startswith(suffix)]
        lines = manifest.read_text().splitlines()
        pieces = [line.split(maxsplit=1)[1] for line in lines if line.startswith("piece ")]
        sizes = next(line.split()[1:] for line in lines if line.startswith("sizes "))
        hashes = next(line.split()[1:] for line in lines if line.startswith("digests "))
        assert len(pieces) == len(sizes) == len(hashes) == 4
        for name, size, sha in zip(pieces, sizes, hashes, strict=True):
            piece = folder / name
            assert Path(name).name == name and piece.stat().st_size == int(size) and digest(piece) == sha
            yield model_key, piece.stem.rsplit("-", 1)[1], piece, sha, digest(source)


def onnx_types(graph):
    result = {}
    for value in [*graph.input, *graph.output, *graph.value_info]:
        tensor = value.type.tensor_type
        dims = [d.dim_value if d.HasField("dim_value") else d.dim_param or "?" for d in tensor.shape.dim]
        result[value.name] = (dims, onnx.TensorProto.DataType.Name(tensor.elem_type))
    for value in graph.initializer:
        result[value.name] = (list(value.dims), onnx.TensorProto.DataType.Name(value.data_type))
    return result


def int_attribute(node, name, default):
    return next((onnx.helper.get_attribute_value(a) for a in node.attribute if a.name == name), default)


def inventory(model, stage, path):
    raw = onnx.load(path, load_external_data=False)
    inferred = onnx.shape_inference.infer_shapes(raw, check_type=True, strict_mode=True)
    types = onnx_types(inferred.graph)
    for ordinal, node in enumerate(inferred.graph.node):
        if node.op_type not in CONV:
            continue
        x, weights, y = types[node.input[0]], types[node.input[1]], types[node.output[0]]
        for shape, _ in (x, weights, y):
            assert len(shape) == 4 and all(isinstance(d, int) and d > 0 for d in shape), (path, node.name, shape)
        yield {
            "id": f"{model}/{stage}/{ordinal:03}",
            "model": model,
            "stage": stage,
            "onnx_index": ordinal,
            "onnx_node": node.name,
            "op": node.op_type,
            "x_nchw": x[0],
            "weights": weights[0],
            "y_nchw": y[0],
            "type_x_weights_y": [x[1], weights[1], y[1]],
            "stride": int_attribute(node, "strides", [1, 1]),
            "pad": int_attribute(node, "pads", [0, 0, 0, 0]),
            "dilation": int_attribute(node, "dilations", [1, 1]),
            "groups": int_attribute(node, "group", 1),
            "cuda_route": cuda_route(model, stage),
            "cuda_dispatch": cuda_dispatch(model, stage, node, x[0], y[0], weights[0]),
            "cadence": frequency(model, stage),
        }


def cuda_route(model, stage):
    if model.startswith("tfix-"):
        return "trt-nchw-f16|opt-in-tfix-native-net-" + ("batch1" if stage == "encode" else "batch6")
    if not model.startswith("drba-"):
        return "hors inventaire RC11"
    if model == "drba-v2-lite-s05-2176x3840":
        return "trt-pieces-4k-f16|conditioned-single-plan-4k-guard"
    if stage == "encode":
        return "trt-encoder-nchw-f16|opt-in-drba-encoder-batch"
    if stage == "bloc2":
        return "trt-tail-nchw-f16-or-hwc8-guard|drba-tail-native-guard"
    return "trt-block-nchw-f16|opt-in-drba-coarse-native"



def cuda_dispatch(model, stage, node, shape_x, shape_y, weights):
    if model.startswith("tfix-"):
        if stage == "conf":
            return "TFixHead/head_kernel (3 Conv) si compatible | TfixNativeNet plan à couches"
        if weights[-2:] == [1, 1]:
            return "rife_native_layers/fold_pointwise avec DW précédent (aucun dispatch natif séparé)"
        if int_attribute(node, "group", 1) > 1:
            return "rife_native_layers/expand puis fold_pointwise; TfixNativeNet/launch_one HWC FP16"
        if stage == "encode" and shape_x[1] == 3:
            return "TfixNativeNet/launch_one image NCHW → HWC FP16; lot1"
        return "TfixNativeNet/launch_one HWC FP16; réduction éventuelle du split-K FP32"

    if model == "drba-v2-lite-s05-2176x3840":
        return "TensorRT; tactique interne du plan non inférée depuis ONNX"

    if not model.startswith("drba-"):
        return "hors inventaire RC11"

    if stage == "encode":
        if node.op_type == "ConvTranspose":
            return "DrbaBatchEncoder/drba_encoder_projection; projection + réductions 2/4, FP32"
        if shape_x[1] == 3:
            return "DrbaBatchEncoder/conv_kernel image NCHW → HWC FP16, FP32, lot3"
        return "DrbaBatchEncoder/conv_kernel HWC FP16, FP32, lot3"
    if stage in {"bloc0", "bloc1"}:
        if node.op_type == "ConvTranspose":
            return "DrbaCoarseNative/project_planar; projection phases, FP32"
        if shape_x[1] in {58, 109}:
            return "DrbaCoarseNative/entry_grouped HWC FP16 FP32; B0 partiels conservés entre instants"
        if shape_x[1] != shape_y[1]:
            return "DrbaCoarseNative/conv_kernel pas 2, HWC FP16 FP32"
        return "DrbaCoarseNative/coarse::launch résiduel, HWC FP16 FP32"
    if node.op_type == "ConvTranspose":
        return "DrbaTailNative/projection phases et sorties utiles, FP32"
    if shape_x[1] == 109:
        return "DrbaTailNative/conv_with_cache ou conv_glue; HWC112 FP16, partiels FP32"
    if shape_x[1] != shape_y[1]:
        return "DrbaTailNative/conv_kernel pas 2, HWC FP16, FP32"
    return "DrbaTailNative/drba_tail_wino::launch, résiduel Winograd vertical"


def frequency(model, stage):
    if model.startswith("tfix-"):
        return "source encodée une fois" if stage == "encode" else "fenêtre de 6 appuis"
    if model.startswith("drba-"):
        return "trio, réemploi entre instants" if stage == "encode" else "instant"
    return "hors inventaire RC11"


def vulkan_import(path, label):
    output = HERE / "vulkan-import"
    output.mkdir(exist_ok=True)
    results = {}
    for name, args in [("direct", []), ("cooperative", ["--matrices"])]:
        cmd = [str(VULKAN_INFO), str(path), "--vulkan", *args]
        log = output / f"{label}-{name}.log"
        result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=40)
        log.write_text(result.stdout)
        ok = result.returncode == 0 and "Après la préparation Vulkan" in result.stdout
        results[name] = {"ok": ok, "exit": result.returncode, "log": str(log.relative_to(HERE))}
    return results


def main():
    pieces = {}
    rows = []
    for model, stage, path, sha, source_sha in specs():
        assert digest(path) == sha
        key = f"{model}/{stage}"
        convolutions = list(inventory(model, stage, path))
        assert convolutions, key
        imports = vulkan_import(path, key.replace("/", "-"))
        pieces[key] = {"path": str(path.relative_to(ROOT)), "sha256": sha,
                       "source_sha256": source_sha, "convolutions": len(convolutions), "vulkan_import": imports}
        rows.extend(convolutions)
        print(key, len(convolutions), {k: v["ok"] for k, v in imports.items()}, flush=True)
    source_names = [
        "tensorrt_tfix_fused.cpp", "tfix_native_net.cu", "tfix_head.cu",
        "tensorrt_drba_fused.cpp", "drba_encoder_batch.cu", "drba_coarse_native.cu",
        "drba_tail_native.cu", "drba4k_guard.cpp",
    ]
    receipts = {name: digest(CUDA / name) for name in source_names}
    receipts["prepare/rife_native.cpp"] = digest(RC11 / "src/prepare/rife_native.cpp")
    with (HERE / "conv-inventory.tsv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    header = {"scope": "ONNX exact des chemins fusionnés 1080p et DistilDRBA s05 4K. Exécution GPU absente.",
              "rows": len(rows), "pieces": pieces, "source_receipts_rc11": receipts,
              "vulkan_import_tool_sha256": digest(VULKAN_INFO),
              "inventory_sha256": digest(HERE / "conv-inventory.tsv")}
    (HERE / "conv-inventory.json").write_text(json.dumps(header, ensure_ascii=False, indent=2) + "\n")
    print("TOTAL", len(rows), "convolutions", len(pieces), "pièces")


if __name__ == "__main__":
    main()
