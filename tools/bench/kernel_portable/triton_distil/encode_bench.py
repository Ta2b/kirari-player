"""Vérifie l'encodeur sur les deux captures DistilDRBA et leurs sorties ORT FP32."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
import triton

from bench import capture, essai_exclusif, measure
from encode import encode_conv, encode_transpose, encode_transpose_pairs


def weights(path):
    with path.open("rb") as stream:
        def part(shape):
            values = np.fromfile(stream, "<f4", count=np.prod(shape))
            return values.reshape(shape)

        stages = []
        for inputs in (3, 16, 16):
            kernel = part((16, 9, inputs)).transpose(1, 2, 0)
            kernel = np.pad(kernel, ((0, 0), (0, 16 - inputs), (0, 0)))
            stages.append((kernel.astype(np.float16), part((16,))))
        transposed = part((16, 4, 4, 16))
        by_phase = np.empty((4, 4, 16, 16), dtype=np.float16)
        for phase in range(4):
            py, px = divmod(phase, 2)
            for tap in range(4):
                ty, tx = divmod(tap, 2)
                by_phase[phase, tap] = transposed[:, 3 - py - 2 * ty, 3 - px - 2 * tx, :].T
        stages.append((by_phase, part((16,))))
        if stream.read(1):
            raise ValueError(f"Fin de fichier inattendue dans {path}")
    return stages


def verify(actual, expected):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Encodeur DistilDRBA · sortie non finie")
    delta = actual.astype(np.float32) - expected
    peak = float(np.max(np.abs(expected)))
    maximum = float(np.max(np.abs(delta)))
    rms = float(np.sqrt(np.mean(np.square(delta), dtype=np.float64)))
    psnr = 20 * np.log10(peak / rms) if rms else float("inf")
    print(f"  ORT FP32 · {psnr:.2f} dB · RMS {rms:.7f} · écart max {maximum:.6f}", flush=True)
    if maximum > 0.003 or psnr < 80:
        raise ValueError("Encodeur DistilDRBA · écart excessif face à ORT FP32")


def run(args):
    batch, h, w, channels = 3, 272, 480, 16
    block = 64
    opts = dict(num_warps=4, enable_fp_fusion=False)
    grid = (triton.cdiv(h * w // 4, block), batch)
    with essai_exclusif():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            stages = [(torch.as_tensor(matrix, device="cuda"), torch.as_tensor(bias, device="cuda"))
                      for matrix, bias in weights(args.fixtures / "poids.f32")]
            first = torch.empty((batch, h // 2, w // 2, channels), dtype=torch.float16, device="cuda")
            second = torch.empty_like(first)
            output = torch.empty((batch, channels, h, w), dtype=torch.float16, device="cuda")
            image = torch.empty((batch, 3, h, w), dtype=torch.float16, device="cuda")

            common = (
                partial(encode_conv[grid], image, *stages[0], first, h, w, 3, 2, block, **opts),
                partial(encode_conv[grid], first, *stages[1], second, h // 2, w // 2, 16, 1, block, **opts),
                partial(encode_conv[grid], second, *stages[2], first, h // 2, w // 2, 16, 1, block, **opts),
            )

            pair_grid = (triton.cdiv(w // 2, block), h // 2, 2 * batch)
            paired = partial(encode_transpose_pairs[pair_grid], first, *stages[3], output,
                             h // 2, w // 2, block, **opts)
            direct = partial(encode_transpose[(*grid, 4)], first, *stages[3], output,
                             h // 2, w // 2, block, **opts)
            kernels = (*common, paired)
            variants = {}
            if args.compare_transpose_directe:
                variants["Triton direct"] = (*common, direct)
            variants["Triton phases alignées"] = kernels

            def execute(steps):
                for kernel in steps:
                    kernel()

            for tag in ("960.40", "983.00"):
                print(f"{tag} · encodeur des trois images 480×272", flush=True)
                source = np.fromfile(args.fixtures / f"{tag}-in.f16", "<f2").reshape(image.shape)
                image.copy_(torch.as_tensor(source))
                expected = np.fromfile(args.fixtures / f"{tag}-ort.f32", "<f4").reshape(output.shape)
                graphs, outputs = {}, {}
                for label, sequence in variants.items():
                    print(f"  {label}", flush=True)
                    execute(sequence)
                    actual = output.cpu().numpy()
                    verify(actual, expected)
                    graphs[label] = capture(stream, partial(execute, sequence))
                    outputs[label] = actual
                if args.compare_transpose_directe:
                    base, candidate = (v.view(np.uint16) for v in outputs.values())
                    mismatch = np.count_nonzero(base != candidate)
                    print(f"  phases alignées / direct · {mismatch}/{base.size} codes différents", flush=True)
                    if mismatch:
                        raise ValueError("La transposée par paires change des codes FP16")
                order = tuple(graphs)
                samples = {label: [] for label in graphs}
                for label in (order + order[::-1]) * 2:
                    samples[label].extend(measure(stream, graphs[label]))
                for label, values in samples.items():
                    median, p95 = np.percentile(values, (50, 95))
                    print(f"  {label} · {median:.2f} µs de médiane · p95 {p95:.2f} µs", flush=True)
                if args.profil_couches:
                    # La couche précédente vient de produire l'activation lue par cette couche.
                    for i, kernel in enumerate(kernels, 1):
                        layer_graph = capture(stream, kernel)
                        median, p95 = np.percentile(measure(stream, layer_graph), (50, 95))
                        print(f"  couche {i} · {median:.2f} µs de médiane · p95 {p95:.2f} µs", flush=True)
                    if args.compare_transpose_directe:
                        median, p95 = np.percentile(measure(stream, capture(stream, direct)), (50, 95))
                        print(f"  couche 4, direct · {median:.2f} µs · p95 {p95:.2f} µs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--profil-couches", action="store_true")
    parser.add_argument("--compare-transpose-directe", action="store_true")
    run(parser.parse_args())
