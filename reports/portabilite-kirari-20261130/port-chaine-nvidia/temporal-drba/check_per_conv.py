#!/usr/bin/env python3
"""Teste chaque convolution isolée avec l'import Kirari et compile ses signatures en Slang."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import onnx

from inventory import CONV, VULKAN_INFO, inventory, specs
from prepare import HERE, ROOT, SCRATCH, digest

SLANG = ROOT / "build/rd-slang/usr/bin/slangc"
SHADER = HERE / "conv_reference.slang"


def tensor(model, name):
    return next(v for v in [*model.graph.value_info, *model.graph.input, *model.graph.output]
                if v.name == name)


def isolated(model, node):
    weights = {v.name: v for v in model.graph.initializer}
    constant_nodes = {out: n for n in model.graph.node if n.op_type == "Constant" for out in n.output}
    initializers = [weights[name] for name in node.input[1:] if name in weights]
    constants = [constant_nodes[name] for name in node.input[1:] if name in constant_nodes]
    dynamic = [tensor(model, name) for name in node.input[1:]
               if name and name not in weights and name not in constant_nodes]
    graph = onnx.helper.make_graph([*constants, node], "exact_conv",
                                   [tensor(model, node.input[0]), *dynamic],
                                   [tensor(model, node.output[0])], initializer=initializers)
    result = onnx.helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(result)
    return result


def slang_macros(row):
    batch, ic, ih, iw = row["x_nchw"]
    _, oc, oh, ow = row["y_nchw"]
    _, _, kh, kw = row["weights"]
    stride_y, stride_x = row["stride"]
    pad_y, pad_x, _, _ = row["pad"]
    dil_y, dil_x = row["dilation"]
    values = {"BATCH": batch, "IC": ic, "IH": ih, "IW": iw, "OC": oc, "OH": oh, "OW": ow, "KH": kh,
              "KW": kw, "GROUPS": row["groups"], "STRIDE_Y": stride_y, "STRIDE_X": stride_x,
              "PAD_Y": pad_y, "PAD_X": pad_x, "DILATION_Y": dil_y, "DILATION_X": dil_x,
              "TRANSPOSED": int(row["op"] == "ConvTranspose")}
    return [f"-D{key}={value}" for key, value in values.items()]


def execute(command):
    return subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          check=False, text=True, timeout=30)


def slang_compile(macros, label, work, logs):
    output = work / (label + ".spv")
    compiler = [str(SLANG), str(SHADER), "-entry", "main", "-target", "spirv", "-profile", "spirv_1_5",
                "-O3", *macros, "-o", str(output)]
    validator = ["spirv-val", "--target-env", "vulkan1.2", str(output)]
    log = logs / (label + ".slang.log")
    with log.open("w") as stream:
        built = execute(compiler)
        stream.write(shlex.join(compiler) + "\n" + built.stdout)
        valid = None
        if built.returncode == 0:
            valid = execute(validator)
            stream.write(shlex.join(validator) + "\n" + valid.stdout)
    return {"compile_exit": built.returncode, "validation_exit": valid.returncode if valid is not None else None,
            "sha256": digest(output) if output.is_file() else None, "log": log.name}


def load_jobs(path):
    if path is None:
        return specs()
    pieces = json.loads(path.read_text())["pieces"]
    return ((key.rsplit("/", 1)[0], key.rsplit("/", 1)[1], ROOT / value["path"], value["sha256"], None)
            for key, value in pieces.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs-json", type=Path, help='Objet {"pieces":{"modèle/étape":{"path":"…","sha256":"…"}}}')
    parser.add_argument("--kirari-only", action="store_true", help="Ne présume pas un format Slang FP16")
    parser.add_argument("--output-dir", type=Path, default=HERE / "per-conv")
    parser.add_argument("--scratch-dir", type=Path, default=SCRATCH / "per-conv")
    parser.add_argument("--receipt", type=Path, default=HERE / "per-conv-receipt.json")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work = args.scratch_dir
    work.mkdir(parents=True, exist_ok=True)
    one = work / "exact-convolution.onnx"
    shapes = {}
    result = {"scope": "Chaque nœud ONNX exact importé seul. Aucune exécution GPU.",
              "isolated_import_log": str((args.output_dir / "isolated-kirari-import.ndjson").resolve()), "rows": {},
              "slang_signatures": shapes, "kirari_import_sha256": digest(VULKAN_INFO)}
    if not args.kirari_only:
        result.update(slang_scope="Référence planaire, stockage FP16, sommes FP32",
                      slang_compiler_sha256=digest(SLANG), slang_source_sha256=digest(SHADER))
    log = args.output_dir / "isolated-kirari-import.ndjson"
    with log.open("w") as stream:
        for model, stage, path, sha, _ in load_jobs(args.jobs_json):
            assert digest(path) == sha
            source = onnx.shape_inference.infer_shapes(onnx.load(path, load_external_data=False),
                                                        check_type=True, strict_mode=True)
            for row in inventory(model, stage, path):
                node = source.graph.node[row["onnx_index"]]
                assert node.op_type in CONV
                graph = isolated(source, node)
                onnx.save(graph, one)
                name = row["id"]
                imports = {}
                for mode, flags in [("direct", []), ("cooperative", ["--matrices"])]:
                    command = [str(VULKAN_INFO), str(one), "--vulkan", *flags]
                    completed = execute(command)
                    imports[mode] = completed.returncode == 0 and "Après la préparation Vulkan" in completed.stdout
                    stream.write(json.dumps({"id": name, "mode": mode, "exit": completed.returncode,
                                             "output": completed.stdout}, ensure_ascii=False) + "\n")
                receipt = {"onnx_sha256": digest(one), "kirari_import": imports}
                if not args.kirari_only:
                    assert row["type_x_weights_y"] == ["FLOAT16"] * 3 and len(node.input) == 3
                    macros = slang_macros(row)
                    label = hashlib.sha256("\n".join(macros).encode()).hexdigest()[:16]
                    if label not in shapes:
                        shapes[label] = slang_compile(macros, label, work, args.output_dir)
                    receipt["slang_signature"] = label
                result["rows"][name] = receipt
            print(model, stage, flush=True)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
