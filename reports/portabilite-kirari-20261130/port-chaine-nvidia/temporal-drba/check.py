#!/usr/bin/env python3
"""Compilation CPU des deux patches et des shaders Vulkan existants."""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess

from prepare import BACKEND, HERE, RC11, ROOT, SCRATCH, UPGRADE, digest

RC_DB = UPGRADE / "build/compile_commands.json"
LOCAL_DB = ROOT / "build/linux-prefix-cuda-release/compile_commands.json"
CONVERGENCE = UPGRADE / "portable-convergence-source-v2"
PATCH_RECEIPT = HERE / "patch-receipt.json"


def run(argv: list[str], cwd: Path, log: Path) -> None:
    with log.open("w") as out:
        out.write(shlex.join(argv) + "\n")
        out.flush()
        subprocess.run(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, check=True, timeout=100)


def compile_patch(name, proof) -> dict:
    rc = name.startswith("0001-rc11-")
    db = json.loads((RC_DB if rc else LOCAL_DB).read_text())
    target = SCRATCH / name
    result = {}
    files = [rel for rel in proof["files"] if rel.endswith(".cpp")]
    if rc and (CONVERGENCE / "src-tree").is_dir():
        files.append(BACKEND + "vulkan_backend.cpp")
    for rel in files:
        cpp = target / rel
        convergence_file = rel not in proof["files"]
        if convergence_file:
            cpp = CONVERGENCE / "src-tree" / rel
        else:
            assert digest(cpp) == proof["files"][rel]["candidate"]
        row, = [r for r in db if r["file"].endswith("/" + rel)]
        original = shlex.split(row["command"])
        flags = [original[0], "-I" + str(target / "src")]
        if convergence_file:
            flags += [
                "-I" + str(CONVERGENCE / "src-tree/src"),
                "-I" + str(CONVERGENCE / "mini-build/rife_private_spirv"),
            ]
        if rel.startswith("tests/"):
            flags += ["-I" + str((RC11 if rc else ROOT) / "tests/unit/vk_backend")]
        skip = False
        for item in original[1:]:
            if skip:
                skip = False
                continue
            if item == "-o":
                skip = True
                continue
            if item == "-c" or item == row["file"]:
                continue
            flags.append(item.replace(str(UPGRADE / "src"), str(RC11)) if rc else item)
        label = "rc11" if rc else "local"
        log = HERE / f"{label}-{Path(rel).stem}.compile.log"
        run(flags + ["-Werror", "-fsyntax-only", str(cpp)], Path(row["directory"]), log)
        result[rel] = {"sha256": digest(cpp), "log": log.name, "status": "PASS"}
    return result


def compile_shaders() -> dict:
    generated = RC_DB.parent / "src/kernels/glsl"
    source = RC11 / "src/kernels/glsl"
    parent = RC_DB.parent / "src/gpu/vulkan/compute/kirari_vk_compute_spirv"
    result = {}
    for stem in ["rgb_window", "rife_frames", "drba_fused_pre", "drba_fused_finish"]:
        artifact = SCRATCH / (stem + "_f16.spv")
        compile_log = HERE / (stem + ".glslc.log")
        validate_log = HERE / (stem + ".spirv-val.log")
        run(["glslc", "--target-env=vulkan1.2", "-Werror", "-O", "-I", str(generated), "-I", str(source),
             "-DKIRARI_TENSOR_F16", "-o", str(artifact), str(source / (stem + ".comp"))],
            ROOT, compile_log)
        run(["spirv-val", "--target-env", "vulkan1.2", str(artifact)], ROOT, validate_log)
        result[stem] = {"sha256": digest(artifact), "original_exact": digest(artifact) == digest(parent / artifact.name)}
    return result


def main():
    result = {"gpu_executed": False, "cpp_syntax": {}, "shaders_vulkan_1_2": {}}
    for name, proof in json.loads(PATCH_RECEIPT.read_text()).items():
        result["cpp_syntax"][name] = compile_patch(name, proof)
        print(name, "PASS", len(result["cpp_syntax"][name]), flush=True)
    result["shaders_vulkan_1_2"] = compile_shaders()
    (HERE / "compile-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print("SPIR-V validé", len(result["shaders_vulkan_1_2"]), flush=True)


if __name__ == "__main__":
    main()
