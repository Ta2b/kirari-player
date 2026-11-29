"""Émet hors ligne le SPIR-V Kernel de SPAN Balanced pour Intel Arc A770 (DG2)."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import triton
from triton.backends.compiler import GPUTarget

from compile_amd import essai_exclusif, sources


# Profil A770 conservateur. La propriété de sondage évite d'interroger un pilote
# depuis la machine de compilation. Aucun support DPAS n'est imposé au SPIR-V.
TARGET = {
    "__intel_already_queried_extensions__": True,
    "device_id": 0x56A0,
    "gpu_eu_count": 512,
    "gpu_subslice_count": 32,
    "max_work_group_size": 1024,
    "max_num_sub_groups": 32,
    "sub_group_sizes": [16, 32],
    "has_subgroup_matrix_multiply_accumulate": False,
    "has_2d_block_io": False,
}


def compile_network(destination, body_tuned, fuse_gates):
    report = {}
    warp = 16
    target = GPUTarget("xpu", TARGET, warp)
    for name, source, options, grid, arguments in sources(body_tuned, fuse_gates):
        binary = triton.compile(source, target=target, options={**options, "warp_size": warp})
        file = destination / f"{name}.spv"
        file.write_bytes(binary.asm["spv"])
        subprocess.run(["spirv-val", "--target-env", "spv1.4", file], check=True)
        text = subprocess.check_output(["spirv-dis", file], text=True)
        entry = re.search(rf'OpEntryPoint Kernel (%\w+) "{re.escape(binary.name)}"', text)
        code, metadata = binary.asm["llir"], binary.metadata
        threads = metadata.warp_size * metadata.num_warps
        if not entry or f"OpExecutionMode {entry[1]} LocalSize {threads} 1 1" not in text:
            raise ValueError(f"Entrée SPIR-V incompatible : {name}")
        kernel = re.search(rf'{re.escape(entry[1])} = OpFunction[^\n]*\n(.*?)OpFunctionEnd', text, re.S)
        if not kernel or kernel[1].count("OpFunctionParameter") != arguments + bool(metadata.shared):
            raise ValueError(f"Signature SPIR-V incompatible : {name}")
        report[name] = {
            "taille": file.stat().st_size,
            "partage": metadata.shared,
            "threads": threads,
            "scratch": metadata.global_scratch_size + metadata.profile_scratch_size,
            "grille": grid,
            "symbole": binary.name,
            "arguments": arguments,
            "dpas": "dpas" in code.lower(),
        }
        print(f"{name} : {file.stat().st_size:,} octets", flush=True)
    (destination / "rapport.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sortie", type=Path)
    parser.add_argument("--body-tuned", type=int, nargs=3)
    parser.add_argument("--fuse-gates", action="store_true")
    args = parser.parse_args()
    if args.fuse_gates and not args.body_tuned:
        parser.error("--fuse-gates nécessite --body-tuned")
    args.sortie.mkdir(exist_ok=True, parents=True)
    with essai_exclusif(), tempfile.TemporaryDirectory(dir=args.sortie) as temp:
        os.environ["TRITON_CACHE_DIR"] = temp
        os.environ["TRITON_DISABLE_LINE_INFO"] = "1"
        os.environ["TRITON_INTEL_DEVICE_ARCH"] = "dg2"
        compile_network(args.sortie, args.body_tuned, args.fuse_gates)
