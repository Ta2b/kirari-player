"""Compare les huit convolutions résiduelles B0/B1 sur des captures ORT."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from bench import essai_exclusif
from body_bench import BLOCKS, block_oracle, read_model, snr, upload_block
from chain_bench import compare_timings
from glue_bench import cut_captures
from residual_pairs import bind_residual_pairs


def prepare_cases(model, pairs, blocks):
    tags = [
        ("/Concat_output_0", (58, 68, 120)),
        ("/block1/Concat_output_0", (109, 136, 240)),
    ]
    oracles = [block_oracle(path, layers) for path, layers in zip(blocks, BLOCKS[:2], strict=True)]
    return [
        (label, [oracle(x[None, ...])[1:10] for oracle, x in zip(oracles, values, strict=True)])
        for label, _, values in cut_captures(model, pairs, tags)
    ]


def run_residuals(operations):
    for operation in operations:
        operation()


def compare_residuals(stream, layers, weights, reference):
    # Démarrer de la même activation après la deuxième convolution descendante.
    # Ce seed ne doit pas être réécrit par le ping-pong, même entre deux rejeux.
    seed = torch.as_tensor(np.ascontiguousarray(reference[0].transpose(1, 2, 0)), device="cuda")
    variants = {}
    for variant in ("direct", "paires"):
        outputs, operations = upload_block(layers, weights, None)
        residuals = operations[2:10]
        if variant == "paires":
            residuals = [bind_residual_pairs(layer, op)
                         for layer, op in zip(layers[2:10], residuals, strict=True)]
        first = residuals[0]
        residuals[0] = partial(first.func, seed, *first.args[1:], **first.keywords)
        variants[variant] = (outputs[2:10], residuals)

    direct_states = []
    for variant, (outputs, residuals) in variants.items():
        qualities = []
        a_b_qualities = []
        identical = 0
        value_count = 0
        for index, (out, op, expected) in enumerate(zip(outputs, residuals, reference[1:], strict=True)):
            op()
            actual = out.cpu().numpy().transpose(2, 0, 1)
            if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                raise ValueError(f"{variant} · résidu {index + 1} · activation non finie")
            quality = snr(actual, expected)
            qualities.append(quality)
            if quality < 45:
                raise ValueError(f"{variant} · résidu {index + 1} · {quality:.2f} dB")
            if variant == "direct":
                direct_states.append(actual)
            else:
                direct = direct_states[index]
                a_b_qualities.append(snr(actual, direct))
                identical += np.count_nonzero(actual.view(np.uint16) == direct.view(np.uint16))
                value_count += actual.size
        details = (f" · direct minimum {min(a_b_qualities):.2f} dB"
                   f" · {identical}/{value_count} codes identiques" if a_b_qualities else "")
        print(f"  {variant} · ORT minimum {min(qualities):.2f} dB{details}", flush=True)

    compare_timings(stream, {name: partial(run_residuals, operations)
                             for name, (_, operations) in variants.items()}, "huit résidus")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("blocks", type=Path, nargs=2)
    args = parser.parse_args()
    cases = prepare_cases(args.model, args.pairs, args.blocks)
    weights = [list(read_model(path, layers)) for path, layers in zip(args.blocks, BLOCKS[:2], strict=True)]
    with essai_exclusif():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for label, references in cases:
                for index, (layers, packed, reference) in enumerate(
                        zip(BLOCKS[:2], weights, references, strict=True)):
                    print(f"{label} · B{index}", flush=True)
                    compare_residuals(stream, layers, packed, reference)


if __name__ == "__main__":
    main()
