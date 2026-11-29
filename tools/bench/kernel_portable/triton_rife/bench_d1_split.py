"""Compile une variante du D1 en deux lancements et prépare le comparatif AOT."""
import argparse
import json
import shutil
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from bench import essai_exclusif, samples
from bench_d1 import quality, read_fixture
from bench_tail import Package
from d1_split import d1_from_flow, prepare_d1_flow
from finish import FINISH_OPTIONS


def compile_candidate(reference, dest, tile, block):
    origin = json.loads((reference / "plan.json").read_text())
    if origin["arch"] not in ("sm89", "gfx1152"):
        raise ValueError("Le banc vise sm89 ou gfx1152")
    amd = origin["arch"] == "gfx1152"
    target = GPUTarget("hip", "gfx1152", 32) if amd else GPUTarget("cuda", 89, 32)
    ext = "hsaco" if amd else "cubin"
    isa = "amdgcn" if amd else "ptx"
    h, w = origin["forme"]
    flow_tile = 128
    kernels = {
        "prepare_flow": (prepare_d1_flow, {"H": h, "W": w, "TILE": flow_tile, "LITE": False},
                         (triton.cdiv(h * w, flow_tile), 1, 1)),
        "d1_from_flow": (d1_from_flow, {"H": h, "W": w, "BM": tile, "ONNX_GRID": False},
                         (triton.cdiv(w // 2, tile), h // 2, 1)),
    }
    dest.mkdir(parents=True, exist_ok=True)
    if dest.resolve() == reference.resolve():
        raise ValueError("Le candidat doit être préparé dans un dossier distinct")
    if block:
        origin["noyaux"].pop("d1")
        for spec in origin["noyaux"].values():
            filename = spec["fichier"]
            shutil.copy2(reference / filename, dest / filename)
    else:
        origin["noyaux"] = {}
        origin["poids"] = {name: origin["poids"][name] for name in ("d1_w", "d1_b")}
    for spec in origin["poids"].values():
        filename = spec["fichier"]
        shutil.copy2(reference / filename, dest / filename)
    for key, (function, constants, grid) in kernels.items():
        sig = {name: "constexpr" if name in constants else "*fp32" if name == "Bias" else "*fp16"
               for name in function.arg_names}
        ptrs = len(sig) - len(constants)
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(ptrs)}
        source = ASTSource(function, sig, constexprs=constants, attrs=attrs)
        program = triton.compile(source, target=target, options=dict(num_warps=4, **FINISH_OPTIONS))
        meta = program.metadata
        if meta.global_scratch_size or meta.profile_scratch_size:
            raise RuntimeError(f"{key} exige un scratch implicite")
        filename = f"{key}.{ext}"
        (dest / filename).write_bytes(program.asm[ext])
        (dest / f"{key}.{isa}").write_text(program.asm[isa])
        origin["noyaux"][key] = {"fichier": filename, "entree": program.name, "grille": grid,
                                 "threads": meta.warp_size * meta.num_warps, "partage": meta.shared,
                                 "pointeurs_utiles": ptrs}
    origin["tuile_conv"] = tile
    (dest / "plan.json").write_text(json.dumps(origin, indent=2) + "\n")
    print(json.dumps(origin), flush=True)


def compare(torch, inputs, reference, candidate, repeats, block):
    h, w = reference.shape
    if candidate.shape != reference.shape or list(inputs[0].shape[1:]) != reference.shape:
        raise ValueError("Les deux paquets et la fixture doivent avoir la même taille")
    expected_flow = torch.full((h, w, 4), float("nan"), device="cuda", dtype=torch.float16)
    expected_head = torch.full((h // 2, w // 2, 16), float("nan"), device="cuda", dtype=torch.float16)
    flow = torch.full_like(expected_flow, float("nan"))
    head = torch.full_like(expected_head, float("nan"))
    stream = lambda: torch.cuda.current_stream().cuda_stream
    params = reference.weights
    d1_args = (params["d1_w"], params["d1_b"])
    if any(not torch.equal(params[key], candidate.weights[key]) for key in ("d1_w", "d1_b")):
        raise ValueError("Poids divergents")

    def before():
        reference.launch("d1", stream(), *inputs, *d1_args, expected_flow, expected_head)

    def prepare_flow():
        candidate.launch("prepare_flow", stream(), *inputs[3:], flow)

    def convolution():
        candidate.launch("d1_from_flow", stream(), *inputs[:3], inputs[6], *d1_args, flow, head)

    def after():
        prepare_flow()
        convolution()

    remaining = ()
    if block:
        def arena():
            return tuple(torch.full(shape, float("nan"), device="cuda", dtype=torch.float16)
                         for shape in ((h // 4, w // 4, 32), (h // 4, w // 4, 32), (4, h, w), (h, w)))

        ref_tail, split_tail = arena(), arena()

        def tail(package, activation, previous, destination):
            r0, r1, output_flow, output_mask = destination
            weights = package.weights
            package.launch("second", stream(), activation, weights["conv_w"], weights["conv_b"], r0)
            for i in range(8):
                package.launch("residual", stream(), r0, weights["body_w"][i], weights["body_b"][i],
                               weights["body_s"][i], r1)
                r0, r1 = r1, r0
            package.launch("tail", stream(), r0, weights["tail_w"], weights["tail_b"], previous,
                           output_flow, output_mask)

        candidate_tail = candidate if "tail" in candidate.functions else reference

        def run_reference():
            before()
            tail(reference, expected_head, expected_flow, ref_tail)

        def run_candidate():
            after()
            tail(candidate_tail, head, flow, split_tail)

        remaining = (("flot_final", split_tail[2], ref_tail[2]), ("masque_final", split_tail[3], ref_tail[3]))
    else:
        run_reference, run_candidate = before, after

    run_reference()
    run_candidate()
    torch.cuda.synchronize()
    precision = {"flot": quality(torch, flow, expected_flow), "activation": quality(torch, head, expected_head)}
    for name, output, expected in remaining:
        precision[name] = quality(torch, output, expected)
    if any(result["diff_fp16"] for result in precision.values()):
        raise RuntimeError(f"Sorties FP16 différentes : {precision}")
    print(json.dumps({"forme": [h, w], "perimetre": "bloc" if block else "d1", "precision": precision}), flush=True)
    if repeats:
        order = (("fusionne", run_reference), ("flot_puis_warp_conv", run_candidate))
        results = {name: [] for name, _ in order}
        for name, execute in (*order, *order[::-1]):
            results[name].append(samples(torch, execute, repeats))
        if not block:
            results["flot_seul"] = samples(torch, prepare_flow, repeats)
            results["warp_conv_seul"] = samples(torch, convolution, repeats)
        print(json.dumps({"rejeu_abba_ms": results}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    job = p.add_mutually_exclusive_group(required=True)
    job.add_argument("--compile", type=Path)
    job.add_argument("--candidat", type=Path)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--tile", type=int, choices=(16, 32), default=16)
    p.add_argument("--passes", type=int, default=60)
    p.add_argument("--bloc", action="store_true",
                   help="Prépare ou mesure la seconde convolution, les résidus et la tête avec D1")
    args = p.parse_args()
    if args.compile:
        compile_candidate(args.reference, args.compile, args.tile, args.bloc)
    else:
        if not args.fixture or args.passes < 0:
            p.error("--candidat nécessite --fixture et --passes doit être positif ou nul")
        import torch
        with essai_exclusif():
            inputs = read_fixture(torch, args.fixture)
            reference = Package(args.reference, torch)
            try:
                candidate = Package(args.candidat, torch)
                try:
                    compare(torch, inputs, reference, candidate, args.passes, args.bloc)
                finally:
                    torch.cuda.synchronize()
                    candidate.close()
            finally:
                reference.close()
