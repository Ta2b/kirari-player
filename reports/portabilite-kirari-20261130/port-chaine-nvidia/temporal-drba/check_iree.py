#!/usr/bin/env python3
"""Importe et compile vers Vulkan les pièces ONNX exactes. Aucun lancement GPU."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from prepare import HERE, ROOT, SCRATCH, digest

IREE_HELPER = HERE.parents[1] / "iree-burn/run_iree.py"
SCRATCH_IREE = SCRATCH / "iree"
PREFIX = SCRATCH_IREE / "tool"


def load_helper(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(IREE_HELPER.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def run(cmd, log, timeout):
    with log.open("w") as out:
        out.write(" ".join(map(str, cmd)) + "\n")
        out.flush()
        env = {**os.environ, "PYTHONPATH": str(PREFIX), "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            completed = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, timeout=timeout)
            return completed.returncode
        except subprocess.TimeoutExpired:
            out.write(f"Arrêt après {timeout} secondes.\n")
            return 124


def compile_no_mma(compiler, graph, executable, output, label, helper):
    flags = [compiler, "--iree-hal-target-device=vulkan", "--iree-vulkan-target=ada",
             "--iree-vulkan-dispatch-abi=descriptors", "--iree-opt-numeric-precision-reduction=false"]
    def stage(name, args, data=None):
        with tempfile.TemporaryDirectory(dir=SCRATCH_IREE) as directory:
            log = Path(directory) / "stage.log"
            response = helper.run(name, [*flags, *args], log, data)
            log.replace(output / (label + "." + name + ".log"))
            return response

    rc, source = stage("sources", ["--compile-to=executable-sources", graph, "-o", "-"])
    if rc:
        return rc, "sources"
    modified, _, _ = helper.remove_mma_capabilities(source)
    rc, configured = stage("config", ["--compile-from=executable-sources",
                                      "--compile-to=executable-configurations", "-", "-o", "-"], modified)
    if rc:
        return rc, "config"
    rc, _ = stage("compile", ["--compile-from=executable-configurations", "-", "-o", executable], configured)
    return rc, "compile"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infer-onnx-shapes", action="store_true")
    parser.add_argument("--no-mma", action="store_true")
    parser.add_argument("--split-tfix-encoder-resize", action="store_true")
    args = parser.parse_args()
    if args.split_tfix_encoder_resize and not args.infer_onnx_shapes:
        parser.error("--split-tfix-encoder-resize requiert --infer-onnx-shapes")
    name = "iree-inferred" if args.infer_onnx_shapes else "iree"
    if args.no_mma:
        name += "-no-mma"
    if args.split_tfix_encoder_resize:
        name += "-split-encoder-resize"
    output = HERE / name
    helper = load_helper(IREE_HELPER, "run_iree")
    if args.no_mma:
        no_mma = load_helper(IREE_HELPER.with_name("no_mma_iree.py"), "no_mma_iree")
    output.mkdir(exist_ok=True)
    SCRATCH_IREE.mkdir(parents=True, exist_ok=True)
    descriptor = helper.unpack("compiler", PREFIX)
    compiler = PREFIX / helper.NATIVE / "iree-compile"
    result = {"shape_metadata_inferred": args.infer_onnx_shapes, "no_mma": args.no_mma,
              "split_encoder_resize": args.split_tfix_encoder_resize, "scope": "ONNX FP16 exact → torch MLIR → IREE Vulkan Ada. Sans exécution GPU.",
              "compiler_sha256": digest(compiler), "pieces": {}}
    try:
        cap = run([compiler, "--version"], output / "compiler.log", 10)
        if cap:
            raise RuntimeError(f"iree-compile --version a échoué ({cap})")
        manifest = json.loads((HERE / "conv-inventory.json").read_text())
        for component, specification in manifest["pieces"].items():
            if args.split_tfix_encoder_resize and not (component.startswith("tfix-") and component.endswith("/encode")):
                continue
            model = ROOT / specification["path"]
            assert digest(model) == specification["sha256"]
            label = component.replace("/", "-")
            graph = SCRATCH_IREE / "current.mlir"
            executable = SCRATCH_IREE / "current.vmfb"
            graph.unlink(missing_ok=True)
            executable.unlink(missing_ok=True)
            import_log = output / (label + ".import.log")
            compile_log = output / (label + ".compile.log")
            model_for_import = model
            if args.infer_onnx_shapes:
                import onnx
                raw = onnx.load(model, load_external_data=False)
                inferred = onnx.shape_inference.infer_shapes(raw, check_type=True, strict_mode=True)
                assert raw.graph.node == inferred.graph.node and raw.graph.initializer == inferred.graph.initializer
                if args.split_tfix_encoder_resize:
                    resize = inferred.graph.node[-1]
                    assert resize.op_type == "Resize" and resize.output[0] == inferred.graph.output[0].name
                    core = onnx.utils.Extractor(inferred).extract_model(
                        [value.name for value in inferred.graph.input], [resize.input[0]])
                    assert [node for node in core.graph.node if node.op_type == "Conv"] == [
                        node for node in inferred.graph.node if node.op_type == "Conv"]
                    orig_init = {weight.name: weight for weight in inferred.graph.initializer}
                    assert all(weight == orig_init[weight.name] for weight in core.graph.initializer)
                    inferred = core
                model_for_import = SCRATCH_IREE / "current.onnx"
                onnx.checker.check_model(inferred)
                onnx.save(inferred, model_for_import)
            import_status = run([sys.executable, "-m", "iree.compiler.tools.import_onnx", model_for_import, "-o", graph],
                                import_log, 30)
            compile_status = None
            compile_stage = None
            if import_status == 0 and args.no_mma:
                compile_status, compile_stage = compile_no_mma(
                    compiler, graph, executable, output, label, no_mma)
                compile_log = output / (label + "." + compile_stage + ".log")
            elif import_status == 0:
                compile_stage = "compile"
                compile_status = run([compiler, "--iree-hal-target-device=vulkan", "--iree-vulkan-target=ada",
                                      "--iree-vulkan-dispatch-abi=all", graph, "-o", executable],
                                     compile_log, 35)
            result["pieces"][component] = {
                "onnx_sha256": specification["sha256"], "imported_onnx_sha256": digest(model_for_import), "convolutions": specification["convolutions"],
                "import_exit": import_status, "import_log": str(import_log.relative_to(HERE)),
                "compile_exit": compile_status, "compile_stage": compile_stage,
                "compile_log": str(compile_log.relative_to(HERE)) if compile_status is not None else None,
                "vmfb_sha256": digest(executable) if compile_status == 0 else None,
            }
            (HERE / (name + "-receipt.json")).write_text(json.dumps(result, indent=2) + "\n")
            print(component, import_status, compile_status, flush=True)
    finally:
        os.close(descriptor)
        (PREFIX / helper.LARGE_LIB).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
