"""Recompile les noyaux des paquets SPAN pour AMD depuis le même source Triton."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from kernels import (
    gate, project, stencil, stencil_gate, stencil_gate_c48, stencil_gate_c48_split,
    stencil_gate_project, stencil_gate_project_c48, stencil_gate_project_c48_split,
    stencil_relu_c48_split, unshuffle,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "zml"))
from serie import essai_exclusif


def sources(body_tuned, fuse_gates, project_gate=None, compact_c48=False,
            relu_c48_split=False, gate_c48_split=None):
    width, height, bm = 960, 540, 64
    channels = 48 if compact_c48 else 64
    pixels = width * height
    # Les tenseurs B sont les biais FP32 du paquet. Les autres pointeurs sont FP16.
    variants = [
        ("unshuffle",unshuffle,[width,height]),
        ("stem",stencil,[width,height,16,channels,False,False,bm,False,3]),
        ("relu",stencil,[width,height,channels,channels,True,False,bm,False,3]),
        ("plain",stencil,[width,height,channels,channels,False,False,bm,False,3]),
        ("pixel",stencil,[width,height,channels,48,False,True,bm,False,3]),
        ("gate",gate,[pixels,bm]), ("project",project,[pixels,bm]),
    ]
    if fuse_gates:
        variants = [v for v in variants if v[0] not in ("plain", "gate")]
        tile, _, stages = body_tuned
        if compact_c48:
            function = stencil_gate_c48_split if gate_c48_split == "all" else stencil_gate_c48
            variants.append(("stencil_gate", function, [width, height, tile, stages, False]))
        else:
            variants.append(("stencil_gate", stencil_gate, [width, height, tile, stages]))
    if project_gate:
        variants = [variant for variant in variants if variant[0] != "project"]
        tile, _, stages = project_gate
        function = stencil_gate_project_c48 if compact_c48 else stencil_gate_project
        if gate_c48_split:
            function = stencil_gate_project_c48_split
        variants.append(("stencil_gate_project", function,
                         [width, height, tile, stages, False]))
    for name, function, values in variants:
        warps, stages = body_tuned[1:] if name == "stencil_gate" else (4, 3)
        if name == "stencil_gate_project":
            warps, stages = project_gate[1:]
        if body_tuned and name in ("relu", "plain"):
            pixels_per_tile, warps, stages = body_tuned
            if name == "relu" and relu_c48_split:
                function = stencil_relu_c48_split
                values = [width, height, pixels_per_tile, stages]
            else:
                values = [*values[:-3], pixels_per_tile, True, stages]
        constants = dict(zip(function.arg_names[-len(values):], values,strict=True))
        biases = {"B", "PointBias", "ProjectBias"}
        signature = {
            name: "constexpr" if name in constants else "*fp32" if name in biases else "*fp16"
            for name in function.arg_names
        }
        alignment = {(i,):[["tt.divisibility",16]] for i,key in enumerate(signature) if key not in constants}
        pixels_per_group = constants.get("BM", 64)
        work_items = pixels if name != "unshuffle" else pixels * 16
        if name == "unshuffle":
            pixels_per_group = 512
        yield name, ASTSource(function, signature, constexprs=constants, attrs=alignment), {
            "num_warps": warps,
            "num_stages": stages,
        }, triton.cdiv(work_items, pixels_per_group), len(signature) - len(constants) + 2


def compile_network(dest, arch, body_tuned, fuse_gates, project_gate=None, compact_c48=False,
                    relu_c48_split=False, gate_c48_split=None):
    report = {}
    wave = 32 if arch == "gfx1152" else 64
    for name, source, options, grid, arguments in sources(
        body_tuned, fuse_gates, project_gate, compact_c48, relu_c48_split, gate_c48_split,
    ):
        module = triton.compile(source, target=GPUTarget("hip", arch, wave), options=options)
        (dest/(name+".hsaco")).write_bytes(module.asm["hsaco"])
        (dest/(name+".s")).write_text(module.asm["amdgcn"])
        matrix = Counter(re.findall(r"^\s*(v_(?:mfma|wmma)\w*)\s",module.asm["amdgcn"],re.M))
        if name != "unshuffle" and not matrix: raise ValueError(f"{name} sans instructions matricielles")
        report[name] = {
            "taille": len(module.asm["hsaco"]),
            "matrices": dict(matrix),
            "partage": module.metadata.shared,
            "threads": module.metadata.warp_size * module.metadata.num_warps,
            "scratch": module.metadata.global_scratch_size + module.metadata.profile_scratch_size,
            "grille": grid,
            "symbole": module.name,
            "arguments": arguments,
        }
    (dest/"rapport.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print({name: row['matrices'] for name,row in report.items()})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arch",choices=("gfx1152","gfx942"))
    p.add_argument("sortie",type=Path)
    p.add_argument("--body-tuned", type=int, nargs=3, metavar=("PIXELS", "WARPS", "ETAPES"))
    p.add_argument("--fuse-gates", action="store_true")
    p.add_argument("--project-gate", type=int, nargs=3, metavar=("PIXELS", "WARPS", "ETAPES"))
    p.add_argument("--compact-c48", action="store_true")
    p.add_argument("--relu-c48-split", action="store_true")
    p.add_argument("--gate-c48-split", choices=("project", "all"))
    args=p.parse_args()
    if args.fuse_gates and not args.body_tuned:
        p.error("--fuse-gates nécessite --body-tuned")
    if args.project_gate and not args.fuse_gates:
        p.error("--project-gate nécessite --fuse-gates")
    if args.compact_c48 and not args.project_gate:
        p.error("--compact-c48 nécessite --project-gate")
    if (args.relu_c48_split or args.gate_c48_split) and not args.compact_c48:
        p.error("Les variantes scindées nécessitent --compact-c48")
    args.sortie.mkdir(exist_ok=True,parents=True)
    with essai_exclusif(), tempfile.TemporaryDirectory(dir=args.sortie) as temp:
        os.environ["TRITON_CACHE_DIR"]=temp
        compile_network(args.sortie, args.arch, args.body_tuned, args.fuse_gates,
                        args.project_gate, args.compact_c48, args.relu_c48_split, args.gate_c48_split)
