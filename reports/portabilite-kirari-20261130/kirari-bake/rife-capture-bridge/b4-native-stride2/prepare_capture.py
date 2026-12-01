#!/usr/bin/env python3
"""Relie la sonde de lecture CUDA B4 en conservant les objets natifs archivés."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
UPGRADE = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
ARCHIVE = ROOT / "build/chantier-nvidia/graph-recipe-probe/production-v2"
NVCC = Path("/opt/cuda/bin/nvcc")
SYMBOL = "__cudaLaunchKernel"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def logged(argv, cwd, path):
    result = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    path.write_bytes(result.stdout)
    if result.returncode:
        sys.stderr.buffer.write(result.stdout)
        result.check_returncode()


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    require(not (out / "cache").exists(), "dossier de préparation déjà utilisé")
    receipt = json.loads((ARCHIVE / "link.json").read_text())
    cwd = Path(receipt["cwd"])
    require(cwd == UPGRADE / "build", "racine de compilation CUDA différente")
    baseline = UPGRADE / "cert-exact-stage/stage/kirari_backend_tensorrt.so"
    require(sha(baseline) == receipt["baseline_sha256"], "module CUDA de base différent")
    require(sha(ARCHIVE / "kirari_backend_tensorrt.so") == receipt["instrumented_sha256"],
            "module de capture CUDA différent")
    nvcc = subprocess.check_output([NVCC, "--version"], text=True).strip()
    require("release 13.5, V13.5.37" in nvcc, "ABI du stub CUDA hors version 13.5.37")

    original = cwd / "src/gpu/cuda/backend/CMakeFiles/kirari_backend_tensorrt_kernels.dir/rife_native_pick.cu.o"
    undefined = subprocess.check_output(["nm", "--undefined-only", original], text=True)
    require(any(line.endswith(f" U {SYMBOL}") for line in undefined.splitlines()),
            "le noyau archivé n'appelle plus le stub CUDA attendu")
    archive = cwd / "src/gpu/cuda/backend/libkirari_backend_tensorrt_kernels.a"
    embedded = subprocess.check_output(["ar", "p", archive, original.name])
    require(hashlib.sha256(embedded).hexdigest() == sha(original), "objet CUDA archivé différent")
    hook = out / "capture_cuda.o"
    module = out / "kirari_backend_tensorrt.so"
    compile_hook = [
        str(NVCC), "-std=c++20", "-O3", "-DNDEBUG", "-arch=sm_89", "-Xptxas=-v",
        "-Xcompiler=-fPIC,-fvisibility=hidden,-Wall,-Wextra,-Werror",
        "-I", str(UPGRADE / "src/src"), "-c", str(HERE / "capture_cuda.cu"), "-o", str(hook),
    ]
    logged(compile_hook, cwd, out / "compile-hook.log")

    link = receipt["argv"]
    require(link[1:3] == ["-Wl,--wrap=cudaGraphInstantiate", str(ARCHIVE / "capture_production.o")],
            "recette d'édition de liens CUDA différente")
    link[1:3] = [f"-Wl,--wrap={SYMBOL}", str(hook)]
    link = [arg for arg in link if not arg.startswith("-Wl,--dependency-file=")]
    link[link.index("-o") + 1] = str(module)
    logged(link, cwd, out / "link-hook.log")
    exports = subprocess.check_output(["nm", "-D", "--defined-only", module], text=True)
    for symbol in ("kirari_probe_b4_arm", "kirari_probe_b4_read", "kirari_probe_b4_disarm"):
        require(any(line.endswith(f" T {symbol}") for line in exports.splitlines()), f"export absent : {symbol}")

    subprocess.run([sys.executable, "-B", HERE.parent / "cuda-witness/prepare.py", "--out", out,
                    "--capture-b4-module", module], check=True)
    (out / "capture-build.json").write_text(json.dumps({
        "scope": "compilation CPU du relevé CUDA des convolution de pas 2 B4 dans la sonde privée",
        "archive_pick_object_sha256": sha(original),
        "archive_kernels_sha256": sha(archive),
        "module_sha256": sha(module),
        "nvcc": nvcc,
        "compile_argv": compile_hook,
        "link_argv": link,
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args().out.resolve())
