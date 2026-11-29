"""Compare le D1 avec deux lignes de halo partagé à la tuile d'une ligne."""
import argparse
import json
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource

from bench_d1 import essai_exclusif, make_inputs, quality, read_fixture, samples
from d1 import d1
from d1_tile import d1_tile
from finish import FINISH_OPTIONS


def compile_only(path, architecture, tile):
    amd = architecture == "gfx1152"
    target = GPUTarget("hip", "gfx1152", 32) if amd else GPUTarget("cuda", 89, 32)
    constants = dict(H=1088, W=1920, BM=tile, AMD=amd)
    signature = {arg: "constexpr" if arg in constants else "*fp32" if arg == "Bias" else "*fp16"
                 for arg in d1_tile.arg_names}
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(11)}
    source = GluonASTSource(d1_tile, signature, constexprs=constants, attrs=attrs)
    kernel = triton.compile(source, target=target, options=dict(num_warps=4, **FINISH_OPTIONS))
    path.mkdir(parents=True, exist_ok=True)
    suffixes = ("hsaco", "amdgcn", "ttgir") if amd else ("cubin", "ptx", "ttgir")
    for name in suffixes:
        payload = kernel.asm[name]
        (path / f"d1_tile.{name}").write_bytes(payload if isinstance(payload, bytes) else payload.encode())
    print(kernel.metadata)


def weights(torch, path):
    import onnx
    from onnx import numpy_helper

    source = onnx.load(path)
    data = {value.name: numpy_helper.to_array(value).copy() for value in source.graph.initializer
            if value.name.startswith("block4.conv0.0.0.")}
    weight = torch.from_numpy(data["block4.conv0.0.0.weight"])
    if weight.shape != (16, 28, 3, 3) or weight.dtype != torch.float16:
        raise ValueError("Noyau D1 de RIFE 4.25 attendu")
    bias = torch.from_numpy(data["block4.conv0.0.0.bias"]).float().cuda()
    packed = torch.nn.functional.pad(weight, (0, 0, 0, 0, 0, 4)).permute(2, 3, 1, 0).contiguous().cuda()
    return packed, bias


def compare(torch, inputs, params, tile, passes, source):
    h, w = inputs[0].shape[-2:]
    previous = torch.full((h, w, 4), float("nan"), device="cuda", dtype=torch.float16)
    reference = torch.full((h // 2, w // 2, 16), float("nan"), device="cuda", dtype=torch.float16)
    flow = torch.full_like(previous, float("nan"))
    output = torch.full_like(reference, float("nan"))

    def flat():
        return d1[(triton.cdiv(w // 2, 16), h // 2)](
            *inputs, *params, previous, reference, h, w, 16, num_warps=4, **FINISH_OPTIONS)

    def paired():
        return d1_tile[(triton.cdiv(w // 2, tile), triton.cdiv(h // 2, 2))](
            *inputs, *params, flow, output, h, w, tile, False, num_warps=4, **FINISH_OPTIONS)

    flat()
    compiled = paired()
    torch.cuda.synchronize()
    checks = {"flot": quality(torch, flow, previous), "activation": quality(torch, output, reference)}
    if any(check["diff_fp16"] for check in checks.values()):
        raise RuntimeError(f"Différence à {w}×{h}, {source} : {checks}")
    report = {"forme": [h, w], "source": source, "tuile": tile, "precision": checks,
              "registres": compiled.n_regs, "spills": compiled.n_spills}
    if passes:
        times = {"une_ligne": [], "deux_lignes": []}
        configs = (("une_ligne", flat), ("deux_lignes", paired))
        for name, kernel in (*configs, *configs[::-1]):
            times[name].append(samples(torch, kernel, passes))
        report["rejeu_abba_ms"] = times
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    job = parser.add_mutually_exclusive_group(required=True)
    job.add_argument("--compile", type=Path, help="Compile hors ligne pour SM89 ou gfx1152")
    job.add_argument("--onnx", type=Path, help="Exécute la comparaison sur RTX avec les poids ONNX")
    parser.add_argument("--arch", choices=("sm89", "gfx1152"), default="sm89")
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--tile", type=int, choices=(16, 32), default=16)
    parser.add_argument("--passes", type=int, default=60)
    args = parser.parse_args()
    if args.passes < 0:
        parser.error("--passes doit être positif ou nul")
    if args.compile:
        compile_only(args.compile, args.arch, args.tile)
    else:
        import torch
        with essai_exclusif():
            params = weights(torch, args.onnx)
            compare(torch, make_inputs(torch, 32, 48), params, args.tile, 0, "bords")
            compare(torch, make_inputs(torch, 1088, 1920), params, args.tile,
                    0 if args.fixture else args.passes, "synthetique")
            if args.fixture:
                compare(torch, read_fixture(torch, args.fixture), params, args.tile, args.passes, str(args.fixture))
