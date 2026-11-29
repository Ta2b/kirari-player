"""Vérifie les huit résidus Winograd B2 sur les activations du graphe officiel."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from bench import essai_exclusif
from body_bench import BLOCKS, block_oracle, read_model, snr, upload_block
from chain_bench import compare_timings
from glue_bench import cut_captures
from residual_b2 import bind_residual_reuse
from winograd_b2 import WINOGRAD_OPTIONS, winograd_spec, winograd_weights


def prepare_cases(model, captures, block, layers):
    ingress = layers[0]
    shape = (ingress.cin, ingress.h, ingress.w)
    oracle = block_oracle(block, layers)
    return [(label, oracle(x[None])[1:10])
            for label, _, (x,) in cut_captures(model, captures, (("/block2/Concat_output_0", shape),))]


def bind_winograd(layers, operations, transformed):
    layer = layers[2]
    kernel, grid, constants = winograd_spec(layer.h, layer.w)
    route = []
    for op, transformed_weights in zip(operations[2:10], transformed, strict=True):
        image, _, bias, beta, out = op.args
        weights = torch.as_tensor(transformed_weights, device="cuda")
        route.append(partial(kernel[grid], image, weights, bias, beta, out, **constants, **WINOGRAD_OPTIONS))
    return route


def run(operations):
    for operation in operations:
        operation()


def psnr(actual, expected):
    peak = float(np.max(np.abs(expected)))
    delta = actual.astype(np.float32) - expected.astype(np.float32)
    mse = np.mean(np.square(delta), dtype=np.float64)
    return 10 * np.log10(peak**2 / mse) if mse else float("inf")


def compare(stream, layers, weights, transformed, reference):
    layer = layers[2]
    outputs, operations = upload_block(layers, weights, None)
    seed = torch.as_tensor(np.ascontiguousarray(reference[0].transpose(1, 2, 0)), device="cuda")
    routes = {
        "direct": operations[2:10],
        "direct partagé": bind_residual_reuse(operations, layer.h, layer.w)[2:10],
        "Winograd 2D fusionné": bind_winograd(layers, operations, transformed),
    }
    direct = []
    for name, route in routes.items():
        first = route[0]
        route[0] = partial(first.func, seed, *first.args[1:], **first.keywords)
        quality, paired, ort_peaks, direct_peaks = [], [], [], []
        identical, count = 0, 0
        for index, (op, out, ref) in enumerate(zip(route, outputs[2:10], reference[1:], strict=True)):
            op()
            actual = out.cpu().numpy().transpose(2, 0, 1)
            if not np.isfinite(actual).all():
                raise ValueError(f"{name} · résidu {index + 1} · activation non finie")
            quality.append(snr(actual, ref))
            ort_peaks.append(psnr(actual, ref))
            if name == "direct":
                direct.append(actual)
            else:
                paired.append(snr(actual, direct[index]))
                direct_peaks.append(psnr(actual, direct[index]))
                identical += np.count_nonzero(actual.view("<u2") == direct[index].view("<u2"))
                count += actual.size
        details = (f" · SNR direct {min(paired):.2f} dB · PSNR direct {min(direct_peaks):.2f} dB"
                   f" · {identical}/{count} codes identiques" if paired else "")
        print(f"  {name} · SNR ORT {min(quality):.2f} dB · PSNR ORT {min(ort_peaks):.2f} dB{details}", flush=True)
        if min(quality) < 45 or (paired and min(paired) < 45):
            raise ValueError(f"{name} · activation hors tolérance")
    compare_timings(stream, {name: partial(run, route) for name, route in routes.items()}, "huit résidus B2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("bloc_b2", type=Path)
    args = parser.parse_args()
    layers = BLOCKS[2]
    cases = prepare_cases(args.model, args.captures, args.bloc_b2, layers)
    weights = list(read_model(args.bloc_b2, layers))
    transformed = [winograd_weights(weight) for weight, _, _ in weights[2:10]]
    with essai_exclusif():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for label, reference in cases:
                print(label, flush=True)
                compare(stream, layers, weights, transformed, reference)


if __name__ == "__main__":
    main()
