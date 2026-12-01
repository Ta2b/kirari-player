"""Compile hors ligne le prototype de deux résidus C32 consécutifs."""
import argparse
import json
from pathlib import Path
import tempfile

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource

from finish import FINISH_OPTIONS
from residual_pair import residual_c32_pair


def assemble(destination, arch):
    if destination.exists():
        raise FileExistsError(destination)
    amd = arch == "gfx1152"
    height, width, rows, columns = 272, 480, 4, 16
    constants = dict(H=height, W=width, ROWS=rows, COLUMNS=columns, AMD=amd)
    fp32 = {"BiasA", "SlopeA", "BiasB", "SlopeB"}
    signature = {arg: "constexpr" if arg in constants else "*fp32" if arg in fp32 else "*fp16"
                 for arg in residual_c32_pair.arg_names}
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(8)}
    source = GluonASTSource(residual_c32_pair, signature, constexprs=constants, attrs=attrs)
    target = GPUTarget("hip", "gfx1152", 32) if amd else GPUTarget("cuda", 89, 32)
    module = triton.compile(source, target=target, options=dict(num_warps=4, **FINISH_OPTIONS))
    meta = module.metadata
    if meta.global_scratch_size or meta.profile_scratch_size:
        raise ValueError("Le prototype utilise un scratch implicite")
    ext, isa = ("hsaco", "amdgcn") if amd else ("cubin", "ptx")
    name = f"pair.{ext}"
    plan = {"arch": arch, "forme": [height, width, 32], "tuile": [rows, columns], "fichier": name,
            "entree": module.name, "grille": [triton.cdiv(width, columns), triton.cdiv(height, rows), 1],
            "threads": meta.num_warps * meta.warp_size, "partage": meta.shared,
            "pointeurs": [arg for arg in signature if arg not in constants]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="rife-c32-paire-") as root:
        out = Path(root) / "paquet"
        out.mkdir()
        (out / name).write_bytes(module.asm[ext])
        (out / f"pair.{isa}").write_text(module.asm[isa])
        (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        out.rename(destination)
    print(json.dumps(plan))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--arch", choices=("sm89", "gfx1152"), required=True)
    args = parser.parse_args()
    assemble(args.destination, args.arch)
