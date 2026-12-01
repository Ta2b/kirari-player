"""Paquet autonome du graphe SPAN natif et de ses deux points de contrôle."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import onnx
from onnx import numpy_helper

HERE = Path(__file__).resolve().parent
BAKE = HERE.parent
sys.path.insert(0, str(BAKE.parent / "graph-recipe-probe"))
from span_vertical_recipe import recipe, validate, verify_row_lifetimes
sys.path.insert(0, str(BAKE / "span-native-conv"))
from check import cuda_pack, transform
from verify_cpu import RGB_SHA, SOURCE_SHA, sha


def import_pixel():
    spec = importlib.util.spec_from_file_location("span_pixel_check", BAKE / "span-native-pixel/check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_capture(bridge_path, native_recipe_path, trace_path):
    bridge = json.loads(bridge_path.read_text())
    original = json.loads(native_recipe_path.read_text())
    capture = bridge["cuda"]
    require(capture["graph"] == 3 and bridge["model_sha256"] == original["model_sha256"] == SOURCE_SHA
            and capture["recipe_sha256"] == sha(native_recipe_path) and capture["trace_sha256"] == sha(trace_path),
            "Graphe CUDA archivé ou source différents")
    graph = next(row for row in map(json.loads, trace_path.read_text().splitlines()) if row["id"] == 3)
    calls = recipe()
    order = validate(calls, graph)
    require(order == capture["node_order"] == original["mappings"]["3"], "Ordre CUDA différent")
    for item, stored, node, node_id in zip(calls, original["dispatches"], capture["nodes"], order, strict=True):
        comparable = {key: stored[key] for key in item}
        require(item == comparable and node == {"id": node_id, "op": item["op"], "wave": item["wave"],
                "block": item["model_block"], "rows": item["rows"], "reads": item["reads"], "writes": item["writes"]},
                f"Nœud CUDA différent : {node_id}")
    verify_row_lifetimes(calls)
    require(original["tail_outside_capture"] == capture["tail_outside_capture"], "Épilogue archivé différent")
    return original, order


def weights(model_path, archived, raw_root, out):
    require(sha(model_path) == SOURCE_SHA, "Poids SPAN d'origine différents")
    model = onnx.load(model_path)
    init = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    nodes = {node.name: node for node in model.graph.node}
    operands = {}
    for item in archived["dispatches"]:
        for node in item["onnx_operands"]:
            key = (node["op"], item["model_block"] if node["op"] not in ("stem", "cat") else None)
            require(key not in operands or operands[key] == node, "Poids changés en cours de capture")
            operands[key] = node
    operands["pixel", None] = archived["tail_outside_capture"]
    original = {}
    for (role, block), operand in operands.items():
        name = f"{role}-{block}" if block is not None else role
        w, b = [init[key] for key in nodes[operand["node"]].input[1:]]
        require(hashlib.sha256(w.tobytes()).hexdigest() == operand["weights_sha256"] and
                hashlib.sha256(b.tobytes()).hexdigest() == operand["bias_sha256"], f"Poids ONNX différents : {name}")
        rw, rb = (raw_root / f"{prefix}_{role}_{block}.raw" for prefix in ("W", "B"))
        require(np.array_equal(w, np.fromfile(rw, dtype="<f4").reshape(w.shape)) and
                np.array_equal(b, np.fromfile(rb, dtype="<f4")), f"Dump CUDA différent : {name}")
        original[role, block] = (w, b)
        if role == "cat" or (block == 8 and role in ("c3", "attention")):
            continue
        if role in ("c1", "c2", "c3"):
            packed = cuda_pack(transform(w))
        elif role == "attention":
            packed = cuda_pack(w[:, :, 0, 0].T.astype("<f2"))
        elif role == "stem":
            padded = np.pad(w, ((0, 0), (0, 4), (0, 0), (0, 0)))
            packed = cuda_pack(padded.transpose(2, 3, 1, 0).reshape(9, 16, 64).astype("<f2"))
        elif role == "pixel":
            packed = import_pixel().cuda_pack(w)
        else:
            raise ValueError(f"Poids inattendus : {name}")
        packed.tofile(out / f"{name}.u32")
        b.astype("<f4").tofile(out / f"{name}.f32")
    for role, block in (("c3", 8), ("attention", 8), ("cat", None)):
        require((role, block) in original, f"Poids de la dernière porte absents : {role}")
    (c3, b3), (att, ba), (cat, bc) = [original[key] for key in (("c3", 8), ("attention", 8), ("cat", None))]
    with (out / "gate-cat.f16").open("wb") as stream:
        transform(c3).tofile(stream)
        att[:, :, 0, 0].T.astype("<f2").tofile(stream)
        cat[:, :, 0, 0].T.reshape(4, 64, 64).astype("<f2").tofile(stream)
    np.concatenate((b3, ba, bc)).astype("<f4").tofile(out / "gate-cat.f32")
    np.full(1, 0xffffffff, dtype="<u4").tofile(out / "mask.u32")
    return model


def build_plan(out, rgb, w, h, band, order, x, y):
    calls = recipe(h, band, w)
    verify_row_lifetimes(calls, h)
    require(len(order) == len(calls), "Le profil n'a pas le nombre de nœuds annoncé")
    nodes = []
    for node_id, row in zip(order, calls, strict=True):
        dest, = row["writes"]
        a, b = row["rows"]
        nodes.append([node_id, row["op"], row["model_block"] or 0, a, b, dest,
                      *row["reads"], *(["-"] * (5 - len(row["reads"])))])
    nodes.append([len(nodes), "pixel", 0, 0, h, "rgb", "S0", "-", "-", "-", "-"])
    out.mkdir(exist_ok=True)
    lines = ["KIRARI_SPAN_V1", f"{w} {h} {band} {len(nodes)}"]
    lines += [" ".join(map(str, row)) for row in nodes]
    (out / "graph.txt").write_text("\n".join(lines) + "\n")
    # Le producteur span_replay_oracle.load_fixture exporte X.raw en [1,3,1080,1920].
    image = rgb[:, y:y + 2 * h, x:x + 2 * w]
    require(image.shape == (3, 2 * h, 2 * w) and np.isfinite(image).all(), "Image RGB de fixture invalide")
    np.ascontiguousarray(image, dtype="<f2").tofile(out / "input.f16")
    return {"size_internal_wh": [w, h], "band": band, "calls": len(nodes), "crop_xywh": [x, y, 2 * w, 2 * h],
            "plan_sha256": sha(out / "graph.txt"), "input_sha256": sha(out / "input.f16")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "raw", "bridge", "recipe", "trace", "shaders", "out"):
        parser.add_argument(name, type=Path)
    p = parser.parse_args()
    archived, order = verify_capture(p.bridge, p.recipe, p.trace)
    require(sha(p.raw / "X.raw") == RGB_SHA, "Image de capture différente")
    p.out.mkdir(parents=True, exist_ok=True)
    (p.out / "weights").mkdir(exist_ok=True)
    (p.out / "shaders").mkdir(exist_ok=True)
    weights(p.model, archived, p.raw, p.out / "weights")
    conv_proof = BAKE / "span-native-conv"
    authenticated = {
        "stem": json.loads((conv_proof / "results-stem-vulkan-vs-cuda.json").read_text())["spirv_sha256"],
        "relu": json.loads((conv_proof / "results-vulkan-vs-cuda.json").read_text())["spirv_sha256"],
        "gate": json.loads((conv_proof / "results-c3-cpu.json").read_text())["shader_sha256"],
        "gate-cat": "ffb22a2e2f8088ef9270cb4c238218c14f7248300a8c779eb24d3232e8a5bf91",
        "pixel": json.loads((BAKE / "span-native-pixel/results-cpu.json").read_text())["shaders"]["planar"],
    }
    shaders = {}
    for name, reference in authenticated.items():
        src = p.shaders / f"{name}.spv"
        dst = p.out / "shaders" / f"{name}.spv"
        require(sha(src) == reference, f"SPIR-V différent de la preuve isolée : {name}")
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        shaders[name] = sha(dst)
    rgb = np.memmap(p.raw / "X.raw", dtype="<f4", mode="r", shape=(3, 1080, 1920))
    profiles = {
        "captured": build_plan(p.out / "captured", rgb, 960, 540, 128, order, 0, 0),
        "small": build_plan(p.out / "small", rgb, 9, 257, 64, range(125), 436, 308),
        "small-unbanded": build_plan(p.out / "small-unbanded", rgb, 9, 257, 257, range(25), 436, 308),
    }
    receipt = {"schema": 1, "cuda_graph": 3, "cuda_nodes_body": 125,
               "tail_outside_capture": archived["tail_outside_capture"], "trace_sha256": sha(p.trace),
               "model_sha256": SOURCE_SHA, "input_capture_sha256": RGB_SHA, "input_capture_layout": "NCHW FP32 [1,3,1080,1920]",
               "profiles": profiles,
               "weights": {f.name: sha(f) for f in sorted((p.out / "weights").iterdir())},
               "shaders": shaders}
    (p.out / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Paquet préparé : 125+1 dispatchs archivés et 125+1 dispatchs du profil CPU.")


if __name__ == "__main__":
    main()
