"""Remplace la convolution ReLU de SPAN Balanced et compare les paquets AOT."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np


WIDTH, HEIGHT, PAIRS = 960, 540, 64
GRID = (WIDTH * HEIGHT // (2 * PAIRS), 1, 1)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_plan(path):
    manifest = {}
    for line in (path / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if not name or Path(name).name != name or name in (".", "..", "SHA256SUMS") or name in manifest:
            raise ValueError("Nom de fichier du manifeste invalide")
        if sha(path / name) != digest:
            raise ValueError(f"Empreinte invalide pour {name}")
        manifest[name] = digest

    header, *rows = (path / "plan.tsv").read_text().splitlines()
    if header.split("\t")[:3] != ["span-triton-v1", "1920", "1080"]:
        raise ValueError("Plan SPAN 1080p requis")
    kernels, weights, sizes, calls = {}, {}, {}, []
    for row in rows:
        kind, name, *args = row.split("\t")
        if kind == "buffer":
            size, file = args
            sizes[name] = int(size)
            if file != "-":
                if file not in manifest or (path / file).stat().st_size != sizes[name]:
                    raise ValueError(f"Tampon invalide : {name}")
                weights[name] = {"fichier": file, "type": "|u1", "forme": (sizes[name],)}
        elif kind == "kernel":
            file, symbol, x, threads, shared = args
            if file not in manifest:
                raise ValueError(f"Module absent du manifeste : {file}")
            kernels[name] = {"fichier": file, "entree": symbol, "grille": (int(x), 1, 1),
                             "threads": int(threads), "partage": int(shared)}
        elif kind == "launch":
            if args[-2:] != ["0", "0"] or name not in kernels or not set(args[:-2]) <= sizes.keys() | {"X", "Y"}:
                raise ValueError(f"Lancement invalide : {name}")
            pointers = len(args) - 2
            if kernels[name].setdefault("pointeurs_utiles", pointers) != pointers:
                raise ValueError(f"ABI du lancement invalide : {name}")
            calls.append((name, args[:-2]))
        else:
            raise ValueError(f"Instruction du plan inconnue : {kind}")
    if (len(calls) != 27 or sum(name == "relu" for name, _ in calls) != 16
            or sizes.get("stem") != WIDTH * HEIGHT * 64 * 2 or kernels["relu"]["grille"] != GRID):
        raise ValueError("Paquet Balanced C64 à 27 appels requis")
    arch = {".cubin": "sm89", ".hsaco": "gfx1152"}[Path(kernels["relu"]["fichier"]).suffix]
    spec = {"arch": arch, "forme": (2 * HEIGHT, 2 * WIDTH), "poids": weights, "noyaux": kernels}
    return header, spec, sizes, calls, manifest


def check_comparable(reference, candidate):
    header, ref, sizes, calls, sums = load_plan(reference)
    after, got, after_sizes, after_calls, after_sums = load_plan(candidate)
    changes = {label for label in ref["noyaux"] if ref["noyaux"][label] != got["noyaux"].get(label)}
    binary = ref["noyaux"]["relu"]["fichier"]
    different = {name for name in sums if sums[name] != after_sums.get(name)}
    if (header != after or ref["arch"] != got["arch"] or sizes != after_sizes or calls != after_calls
            or sums.keys() != after_sums.keys() or different != {"plan.tsv", binary} or changes != {"relu"}
            or got["noyaux"]["relu"]["entree"] != "stencil_relu_pairs"):
        raise ValueError("Le candidat doit remplacer uniquement le module ReLU")


def assemble(reference, destination):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from pair_stencil import stencil_relu_pairs

    _, plan, _, _, sums = load_plan(reference)
    info = plan["noyaux"]["relu"]
    if destination.exists() or info["entree"] != "stencil" or info["pointeurs_utiles"] != 4:
        raise ValueError("Un plan direct et une nouvelle destination sont requis")
    target = GPUTarget("hip", "gfx1152", 32) if plan["arch"] == "gfx1152" else GPUTarget("cuda", 89, 32)
    const = dict(W=WIDTH, H=HEIGHT, PAIRS=PAIRS, STAGES=1)
    sig = {"X": "*fp16", "F": "*fp16", "B": "*fp32", "Y": "*fp16", **dict.fromkeys(const, "constexpr")}
    source = ASTSource(stencil_relu_pairs, sig, constexprs=const,
                       attrs={(i,): [["tt.divisibility", 16]] for i in range(4)})
    module = triton.compile(source, target=target, options=dict(num_warps=8, num_stages=1))
    meta = module.metadata
    mma, asm = ("v_wmma_", "amdgcn") if target.backend == "hip" else ("mma.sync", "ptx")
    if mma not in module.asm[asm] or meta.global_scratch_size or meta.profile_scratch_size:
        raise ValueError("Le noyau requiert des instructions matricielles sans scratch externe")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="span-relu-paires-") as temporary:
        out = Path(temporary) / "paquet"
        shutil.copytree(reference, out)
        file = info["fichier"]
        (out / file).write_bytes(module.asm[Path(file).suffix[1:]])
        records = (out / "plan.tsv").read_text().splitlines()
        (index,) = (i for i, line in enumerate(records) if line.startswith("kernel\trelu\t"))
        records[index] = "\t".join(map(str, ("kernel", "relu", file, module.name, GRID[0],
                                             meta.num_warps * meta.warp_size, meta.shared)))
        (out / "plan.tsv").write_text("\n".join(records) + "\n")
        (out / "SHA256SUMS").write_text("".join(f"{sha(out / name)}  {name}\n" for name in sorted(sums)))
        check_comparable(reference, out)
        out.rename(destination)
    print(f"{plan['arch']} · 16 ReLU par paires · {destination}", flush=True)


@contextmanager
def open_execution(path, image, torch, package_type):
    _, spec, sizes, calls, _ = load_plan(path)
    kernels = package_type(path, torch, spec)
    try:
        h, w = spec["forme"]
        buffers = {"X": image, "Y": torch.empty(3 * 4 * h * w, dtype=torch.float16, device="cuda"), **kernels.weights}
        for name, size in sizes.items():
            if name not in buffers:
                buffers[name] = torch.empty(size // 2, dtype=torch.float16, device="cuda")

        def run():
            stream = torch.cuda.current_stream().cuda_stream
            for name, args in calls:
                kernels.launch(name, stream, *(buffers[arg] for arg in args))

        yield run, buffers["Y"]
    finally:
        torch.cuda.synchronize()
        kernels.close()


def compare(reference, candidate, image):
    from network import essai_exclusif, sample

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "triton_rife"))
    from bench_tail import Package
    import torch

    check_comparable(reference, candidate)
    pixels = np.fromfile(image, "<f2")
    if pixels.size != 3 * 1920 * 1080 or not np.isfinite(pixels).all():
        raise ValueError("Entrée NCHW 1080p FP16 requise")
    with essai_exclusif():
        gpu_image = torch.from_numpy(pixels).cuda()
        with (open_execution(reference, gpu_image, torch, Package) as (run_ref, ref),
              open_execution(candidate, gpu_image, torch, Package) as (run_pairs, out)):
            run_ref()
            run_pairs()
            if not bool(torch.isfinite(out).all() & torch.isfinite(ref).all()):
                raise ValueError("Sortie 4K non finie")
            mismatch = int(torch.count_nonzero(out.view(torch.int16) != ref.view(torch.int16)))
            delta = out.float().clamp_(0, 1) - ref.float().clamp_(0, 1)
            mse = float(delta.square().mean())
            psnr = float(-10 * np.log10(mse)) if mse else None
            print(json.dumps(dict(image=str(image), codes_differents=mismatch, valeurs=out.numel(), psnr_db=psnr)),
                  flush=True)
            if psnr is not None and psnr < 50:
                raise ValueError("Sortie sous 50 dB face au témoin")
            stream = torch.cuda.Stream()
            graphs = {}
            for name, run in (("direct", run_ref), ("paires", run_pairs)):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    run()
                graphs[name] = graph
            paired = {"direct": [], "paires": []}
            for name in ("direct", "paires", "paires", "direct"):
                result = sample(graphs[name], stream)
                paired[name].append({key: result[key] for key in ("mediane_ms", "p95_ms")})
            print(json.dumps(dict(rejeu_abba_ms=paired)), flush=True)
            for graph in graphs.values():
                graph.reset()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="job", required=True)
    assembly = commands.add_parser("assembler")
    assembly.add_argument("reference", type=Path)
    assembly.add_argument("destination", type=Path)
    gpu = commands.add_parser("mesurer")
    gpu.add_argument("reference", type=Path)
    gpu.add_argument("candidat", type=Path)
    gpu.add_argument("image", type=Path)
    args = cli.parse_args()
    if args.job == "assembler":
        assemble(args.reference, args.destination)
    else:
        compare(args.reference, args.candidat, args.image)
