"""Compare le recalage RGB par paires de lignes à la tuile d'une ligne."""

import argparse
from pathlib import Path

import numpy as np

from body_bench import compile_kernel
from front import bind, finish_specs


VARIANTS = (("ligne", False), ("paire", True))


def aot(destination, architecture):
    destination.mkdir(parents=True, exist_ok=True)
    for label, paired_rows in VARIANTS:
        _, kernel, grid, constants = next(finish_specs(paired_rows=paired_rows))
        compiled, extension = compile_kernel(kernel, constants, architecture)
        (destination / f"{label}.{extension}").write_bytes(compiled.asm[extension])
        assembly = "ptx" if architecture == "sm89" else "amdgcn"
        (destination / f"{label}.{assembly}").write_text(compiled.asm[assembly])
        print(label, compiled.name, grid, compiled.metadata.num_warps * compiled.metadata.warp_size,
              compiled.metadata.shared)


def compare(data):
    import torch

    from bench import cases, check, essai_exclusif
    from chain_bench import compare_timings

    with essai_exclusif():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for label, scale, head_values, pair_values, synthetic in cases(data):
                h, w = pair_values.shape[-2:]
                head = torch.as_tensor(head_values[:20], device="cuda")
                pairs = torch.as_tensor(pair_values, device="cuda")
                rgb = torch.empty((3, h, w), dtype=torch.float16, device="cuda")
                operations = {}
                for name, paired_rows in VARIANTS:
                    label_kernel, kernel, grid, constants = next(finish_specs(h, w, paired_rows=paired_rows))
                    constants["S"] = scale
                    operations[name] = bind((label_kernel, kernel, grid, constants), head, pairs[0], pairs[1], rgb)
                print(label, flush=True)
                operations["ligne"]()
                expected = rgb.cpu().numpy()
                operations["paire"]()
                actual = rgb.cpu().numpy()
                check(actual, expected, 0, "recalage RGB")
                if not np.array_equal(actual.view(np.uint16), expected.view(np.uint16)):
                    raise ValueError("Le recalage par paires diffère dans les codes de zéro")
                if not synthetic:
                    compare_timings(stream, operations, "recalage RGB isolé")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    build = subparsers.add_parser("aot")
    build.add_argument("architecture", choices=("sm89", "gfx1152"))
    build.add_argument("destination", type=Path)
    verify = subparsers.add_parser("comparer")
    verify.add_argument("captures", type=Path)
    args = parser.parse_args()
    if args.operation == "aot":
        aot(args.destination, args.architecture)
    else:
        compare(args.captures)
