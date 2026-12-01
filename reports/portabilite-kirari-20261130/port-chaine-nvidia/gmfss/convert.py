#!/usr/bin/env python3
"""Convertit chaque invocation de convolution GMFSS, à poids et formes exacts."""

import argparse
import collections
import concurrent.futures
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import onnx
from onnx import numpy_helper
import numpy as np

from inventory import specialize


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
KIRARI = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130/build/src/gpu/vulkan/backend/kirari_onnx_info"
IREE = HERE.parents[1] / "iree-burn/run_iree.py"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run(command, log, timeout=30, env=None):
    command = [str(x) for x in command]
    try:
        proc = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", timeout=timeout, check=False)
        status, output = proc.returncode, proc.stdout
    except subprocess.TimeoutExpired as e:
        status, output = 124, (e.stdout or b"").decode(errors="replace") + f"\nArrêt après {timeout} s\n"
    log.write_text(shlex.join(command) + "\n" + output)
    return status, output


def value_info(info):
    return onnx.helper.make_tensor_value_info(info["name"], onnx.TensorProto.DataType.Value(info["dtype"]),
                                              info["shape"])


def isolated(model, precomputed, row):
    node = model.graph.node[row["index"]]
    if node.name != row["node"] or node.op_type != row["op"]:
        raise ValueError(f"Nœud non vérifié : {row['id']}")
    initializers = []
    for info in (row["weight"], row["bias"]):
        if info is None:
            continue
        data = precomputed[info["initializer"]]
        if data.name != info["name"]:
            if (info["initializer_dtype"], info["dtype"]) != ("FLOAT16", "FLOAT"):
                raise ValueError(f"Cast non couvert : {row['id']}")
            data = numpy_helper.from_array(numpy_helper.to_array(data).astype(np.float32), info["name"])
        initializers.append(data)
    graph = onnx.helper.make_graph([node], "conv_gmfss", [value_info(row["input"])], [value_info(row["output"])],
                                   initializer=initializers)
    exact = onnx.helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(exact, full_check=True)
    return exact.SerializeToString(deterministic=True)


def kirari(path, logs, extra, tool):
    modes = {}
    for name, args in (("direct", []), ("cooperative", ["--matrices"])):
        log = logs / f"kirari-{name}.log"
        rc, output = run([tool, path, "--vulkan", *args, *extra], log)
        mode = {"exit": rc, "log": str(log), "prepared": rc == 0 and "Après la préparation Vulkan" in output}
        shaders = [line.split()[1:] for line in output.splitlines() if line.startswith("SPIRV ")]
        if shaders:
            mode["spirv"] = dict(shaders)
        if not mode["prepared"]:
            mode["refusal"] = next((line for line in output.splitlines() if "refus " in line), output.strip()[-600:])
        modes[name] = mode
    return modes


def iree(path, logs, compiler, env, scratch):
    graph, executable = scratch / "conv.mlir", scratch / "conv.vmfb"
    import_log, compile_log = logs / "iree-import.log", logs / "iree-compile.log"
    rc, output = run([sys.executable, "-B", "-m", "iree.compiler.tools.import_onnx", path, "-o", graph],
                     import_log, env=env)
    result = {"import_exit": rc, "import_log": str(import_log), "compile_exit": None}
    if rc:
        result["refusal"] = output.strip()[-600:]
        return result
    flags = [compiler, "--iree-hal-target-device=vulkan", "--iree-vulkan-target=ada",
             "--iree-vulkan-dispatch-abi=descriptors", "--iree-opt-numeric-precision-reduction=false"]
    rc, output = run([*flags, graph, "-o", executable], compile_log, timeout=45, env=env)
    result.update({"compile_exit": rc, "compile_log": str(compile_log),
                   "vmfb_sha256": sha(executable) if rc == 0 else None})
    if rc:
        result["refusal"] = next((line for line in output.splitlines() if "error:" in line), output.strip()[-600:])
    if rc and "no GPU subgroup mma compute ops generated" in output:
        result["without_mma"] = iree_without_mma(flags, graph, executable, logs, env, scratch)
    return result


def iree_without_mma(flags, graph, executable, logs, env, scratch):
    helper = load_helper(IREE.with_name("no_mma_iree.py"))
    source, adapted = scratch / "source.mlir", scratch / "adapted.mlir"
    config = scratch / "config.mlir"
    source_rc, _ = run([*flags, "--compile-to=executable-sources", graph, "-o", source],
                       logs / "iree-without-mma-source.log", env=env)
    result = {"source_exit": source_rc}
    if source_rc:
        return result
    native = source.read_bytes()
    modified, count, removed = helper.remove_mma_capabilities(native)
    adapted.write_bytes(modified)
    rc, _ = run([*flags, "--compile-from=executable-sources", "--compile-to=executable-configurations",
                 adapted, "-o", config], logs / "iree-without-mma-config.log", env=env)
    result.update({"config_exit": rc, "changed_lists": count, "removed_mma_types": removed,
                   "source_sha256": sha(source), "adapted_sha256": sha(adapted)})
    if rc:
        return result
    compile_log = logs / "iree-without-mma-compile.log"
    rc, _ = run([*flags, "--compile-from=executable-configurations", config, "-o", executable],
                compile_log, timeout=45, env=env)
    result.update({"compile_exit": rc, "compile_log": str(compile_log),
                   "vmfb_sha256": sha(executable) if rc == 0 else None})
    return result


def load_helper(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def toolchain(path):
    sys.path.insert(0, str(IREE.parent))
    helper = load_helper(IREE)
    fd = helper.unpack("compiler", path)
    compiler = path / helper.NATIVE / "iree-compile"
    env = {**os.environ, "PYTHONPATH": str(path), "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1"}
    rc, version = run([compiler, "--version"], path / "version.log", env=env)
    if rc:
        os.close(fd)
        raise RuntimeError(version)
    return fd, compiler, env


def convert_row(row, blob, output, scratch, name, mode, kirari_tool, compiler, env):
    logs = output / name
    logs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        work = Path(work)
        path = work / "conv.onnx"
        path.write_bytes(blob)
        if compiler:
            evidence = {"iree": iree(path, logs, compiler, env, work)}
        else:
            evidence = {"kirari_glsl": kirari(path, logs, ["--packed"] if mode == "kirari-packed" else [], kirari_tool)}
    return row["id"], {"onnx_sha256": hashlib.sha256(blob).hexdigest(), **evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("kirari", "kirari-lower", "kirari-packed", "iree", "iree-full"), required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--kirari-tool", type=Path, default=KIRARI)
    parser.add_argument("--iree-retry-from", type=Path)
    args = parser.parse_args()
    output = args.scratch.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scratch = output / "scratch"
    scratch.mkdir(exist_ok=True)
    manifest_path = HERE / "convolutions.json"
    manifest = json.loads(manifest_path.read_text())
    previous = json.loads(args.iree_retry_from.read_text()) if args.iree_retry_from else None
    if previous and (args.mode != "iree" or previous["source_inventory_sha256"] != sha(manifest_path)):
        raise ValueError("le reçu de reprise IREE ne correspond pas à l'inventaire")
    fd, compiler, env = toolchain(output / "iree-tool") if args.mode.startswith("iree") else (None, None, None)
    tools = {"compiler": str(compiler), "compiler_sha256": sha(compiler)} if compiler else {
        "importer": str(args.kirari_tool), "importer_sha256": sha(args.kirari_tool)}
    receipt = {"source_inventory_sha256": sha(manifest_path), "tools": tools, "graphs": {}, "rows": {}}
    dedup = {}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for variant, graph in manifest["graphs"].items():
                path = ROOT / graph["path"]
                if sha(path) != graph["sha256"]:
                    raise ValueError(f"Graphe modifié : {path}")
                if args.mode == "kirari":
                    logs = output / (variant + "-full")
                    logs.mkdir(exist_ok=True)
                    extra = [s for name, info in graph["inputs"].items()
                             for s in ("--input", name + "=" + "x".join(map(str, info["shape"])))]
                    receipt["graphs"][variant] = kirari(path, logs, extra, args.kirari_tool)
                model = onnx.load(path, load_external_data=False)
                if args.mode == "iree-full":
                    with tempfile.TemporaryDirectory(dir=scratch) as work_dir:
                        work = Path(work_dir)
                        full = work / "full.onnx"
                        specialize(model.graph, *manifest["work_size"])
                        inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True,
                                                                     data_prop=True)
                        onnx.save(inferred, full)
                        logs = output / variant
                        logs.mkdir(exist_ok=True)
                        result = iree(full, logs, compiler, env, work)
                        receipt["graphs"][variant] = {"specialized_onnx_sha256": sha(full), **result}
                        print(variant, result["import_exit"], result["compile_exit"], flush=True)
                    (output / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
                    continue
                weights = {v.name: v for v in model.graph.initializer}
                by_row = []
                for row in graph["conv"]:
                    if previous and previous["rows"][row["id"]]["iree"]["compile_exit"] == 0:
                        continue
                    blob = isolated(model, weights, row)
                    key = hashlib.sha256(blob).hexdigest()
                    if key not in dedup:
                        dedup[key] = pool.submit(convert_row, row, blob, output, scratch, f"{variant}-{row['index']}",
                                                 args.mode, args.kirari_tool, compiler, env)
                    by_row.append((row["id"], dedup[key]))
                statuses = collections.Counter()
                for row_id, future in by_row:
                    source_id, evidence = future.result()
                    entry = dict(evidence)
                    if source_id != row_id:
                        entry["identical_to"] = source_id
                    receipt["rows"][row_id] = entry
                    if compiler:
                        ir = entry["iree"]
                        statuses[(ir["import_exit"], ir["compile_exit"])] += 1
                    else:
                        k = entry["kirari_glsl"]
                        statuses[(k["direct"]["prepared"], k["cooperative"]["prepared"])] += 1
                print(variant, len(by_row), dict(statuses), flush=True)
                (output / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    finally:
        if fd is not None:
            os.close(fd)


if __name__ == "__main__":
    main()
