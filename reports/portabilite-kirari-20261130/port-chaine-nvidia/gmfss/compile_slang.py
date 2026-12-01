#!/usr/bin/env python3
"""Compile le shader Slang de référence pour les signatures de toutes les convolutions GMFSS."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import tempfile

from convert import HERE, ROOT, run, sha


SHADER = HERE.parent / "temporal-drba/conv_reference.slang"
COMPILER = ROOT / "build/rd-slang/usr/bin/slangc"


def signature(row):
    n, ic, ih, iw = row["input"]["shape"]
    _, oc, oh, ow = row["output"]["shape"]
    g = row["geometry"]
    kh, kw = g["kernel"]
    sy, sx = g["strides"]
    py, px, _, _ = g["pads"]
    dy, dx = g["dilations"]
    types = {row["input"]["dtype"], row["output"]["dtype"], row["weight"]["dtype"]}
    if row["bias"]:
        types.add(row["bias"]["dtype"])
    if types not in ({"FLOAT"}, {"FLOAT16"}):
        raise ValueError(f"Signature mixte : {row['id']}")
    values = {"BATCH": n, "IC": ic, "IH": ih, "IW": iw, "OC": oc, "OH": oh, "OW": ow,
              "KH": kh, "KW": kw, "GROUPS": g["group"], "STRIDE_Y": sy, "STRIDE_X": sx, "PAD_Y": py,
              "PAD_X": px, "DILATION_Y": dy, "DILATION_X": dx, "TRANSPOSED": int(row["op"] == "ConvTranspose")}
    if types == {"FLOAT"}:
        values["half"] = "float"
    return tuple(f"-D{k}={v}" for k, v in values.items())


def compile_one(output, compiler, macros, label):
    logs = output / label
    logs.mkdir(exist_ok=True)
    library = str(compiler.resolve().parents[1] / "lib")
    env = {**os.environ, "LD_LIBRARY_PATH": library + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
    with tempfile.TemporaryDirectory(dir=output) as temp:
        spirv = Path(temp) / "conv.spv"
        rc, output_text = run([compiler, SHADER, "-entry", "main", "-target", "spirv", "-profile", "spirv_1_5",
                               "-O3", *macros, "-o", spirv], logs / "slang.log", env=env)
        valid = None
        if rc == 0:
            valid, output_text = run(["spirv-val", "--target-env", "vulkan1.2", spirv], logs / "spirv-val.log")
        return {"macros": macros, "compile_exit": rc, "spirv_validation_exit": valid,
                "spirv_sha256": sha(spirv) if valid == 0 else None,
                "refusal": output_text.strip()[-300:] if valid != 0 else None,
                "logs": str(logs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--compiler", type=Path, default=COMPILER)
    args = parser.parse_args()
    output = args.scratch.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = HERE / "convolutions.json"
    manifest = json.loads(manifest_path.read_text())
    rows, jobs = {}, {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for graph in manifest["graphs"].values():
            for row in graph["conv"]:
                macros = signature(row)
                label = hashlib.sha256("\n".join(macros).encode()).hexdigest()[:16]
                if label not in jobs:
                    jobs[label] = pool.submit(compile_one, output, args.compiler, macros, label)
                rows[row["id"]] = {"signature": label, "bias_binding": "weights" if row["bias"] else "zeros"}
        signatures = {label: future.result() for label, future in jobs.items()}
    receipt = {"source_inventory_sha256": sha(manifest_path), "shader_sha256": sha(SHADER),
               "compiler_sha256": sha(args.compiler), "rows": rows, "signatures": signatures,
               "scope": "Convolution planaire isolée FP32 ou stockage FP16 et sommes FP32, compilation sans exécution."}
    (output / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    valid = sum(r["spirv_validation_exit"] == 0 for r in signatures.values())
    print(f"{valid}/{len(signatures)} signatures SPIR-V valides, {len(rows)} invocations couvertes")


if __name__ == "__main__":
    main()
