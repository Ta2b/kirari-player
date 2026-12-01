#!/usr/bin/env python3
"""Extraction du véritable noyau pool TemporalFix : traduction seule, aucun GPU."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import crosstl


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "src/gpu/cuda/backend/tfix_fused_kernels.cu"
SPEC = ROOT / "src/kernels/spec/tfix_fused.h"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(argv, env=None):
    p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=30)
    return {"argv": [str(x) for x in argv], "exit": p.returncode,
            "stdout": p.stdout, "stderr": p.stderr}


def main():
    text = SOURCE.read_text()
    m = re.search(r"^__global__ void pool_kernel\(.*?^}", text, flags=re.M | re.S)
    assert m is not None
    constant = re.search(r"kTfixImage\s*=\s*(\d+)\s*;", SPEC.read_text())
    assert constant and constant[1] == "3"
    kernel = m[0] + "\n"
    # Une seule adaptation explicite pour fermer les dépendances : résoudre
    # le constexpr qualifié du header, sans changer indice, calcul ou type.
    source = HERE / "pool.cu"
    source.write_text(kernel.replace("kernels::kTfixImage", constant[1]))
    result = {"source_path": str(SOURCE.relative_to(ROOT)), "source_sha256": sha(SOURCE),
              "spec_sha256": sha(SPEC), "input_sha256": sha(source),
              "source_lines": [text[:m.start()].count("\n") + 1,
                               text[:m.end()].count("\n") + 1],
              "adaptation": "kernels::kTfixImage -> 3 (constexpr du header)",
              "gpu_executed": False,
              "threadgroup_size": [16, 16, 1]}
    try:
        code = crosstl.translate(str(source), backend="slang", format_output=False,
                                 source_options={"threadgroup_size": (16, 16, 1)})
        out = HERE / "pool.generated.slang"
        out.write_text(code)
        result["translated_sha256"] = sha(out)
    except Exception as e:
        result["translation_error"] = f"{type(e).__name__}: {e}"
    else:
        env = os.environ.copy()
        compiler = ROOT / "build/rd-slang/usr/bin/slangc"
        env["LD_LIBRARY_PATH"] = str(compiler.parent.parent / "lib")
        spv = HERE / "pool.generated.spv"
        result["slangc"] = run([compiler, out, "-entry", "pool_kernel", "-target", "spirv",
                                "-profile", "spirv_1_5", "-o", spv], env)
        if result["slangc"]["exit"] == 0:
            result["spirv_sha256"] = sha(spv)
            result["spirv_val"] = run(["spirv-val", "--target-env", "vulkan1.2", spv])
    serialized = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    (HERE / "result.json").write_text(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
