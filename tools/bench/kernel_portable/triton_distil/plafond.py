"""Estime le plancher DistilDRBA après Winograd F(2×2,3×3) et fusion de chaque étage."""

import argparse
from dataclasses import dataclass
from math import prod
from pathlib import Path

from onnx import load, shape_inference


TENSOR_FP32 = 86.75e12
CUDA_FP32 = 40.1e12
L2 = 2.748e12
DDR = 504e9


@dataclass
class Stage:
    name: str
    bytes_moved: int
    scalar_ops: int = 0
    tensor_ops: int = 0

    def times(self, ddr_fraction):
        return (self.tensor_ops / TENSOR_FP32, self.scalar_ops / CUDA_FP32,
                self.bytes_moved / L2, self.bytes_moved * ddr_fraction / DDR)


def count_convolutions(stage, path, expected_input, *, rgb_tail=False):
    graph = shape_inference.infer_shapes(load(path), strict_mode=True).graph
    shapes = {
        item.name: tuple(dim.dim_value for dim in item.type.tensor_type.shape.dim)
        for item in (*graph.input, *graph.value_info, *graph.output)
    }
    (entry,) = graph.input
    if shapes[entry.name] != expected_input:
        raise ValueError(f"{path.name} : forme d'entrée inattendue")
    weights = {item.name: tuple(item.dims) for item in graph.initializer}
    for node in graph.node:
        if node.op_type in ("Add", "Mul", "LeakyRelu"):
            # Le facteur résiduel garde sa propre frontière d'arrondi FP16 dans ce modèle.
            stage.scalar_ops += prod(shapes[node.output[0]])
            continue
        if node.op_type not in ("Conv", "ConvTranspose"):
            raise ValueError(f"{path.name} : opérateur inattendu {node.op_type}")
        attrs = {a.name: a for a in node.attribute}
        batch, cin, ih, iw = shapes[node.input[0]]
        batch_out, cout, oh, ow = shapes[node.output[0]]
        transposed = node.op_type == "ConvTranspose"
        if transposed and rgb_tail:
            if cout != 52:
                raise ValueError(f"{path.name} : tête RGB inattendue")
            cout = 20
        taps = weights[node.input[1]][-2:]
        if (batch != batch_out or min(batch, cin, cout, ih, iw, oh, ow) <= 0
                or ("group" in attrs and attrs["group"].i != 1)
                or ("dilations" in attrs and tuple(attrs["dilations"].ints) != (1, 1))):
            raise ValueError(f"{path.name} : convolution non couverte {node.name}")
        stride_one = "strides" not in attrs or tuple(attrs["strides"].ints) == (1, 1)
        if not transposed and taps == (3, 3) and stride_one:
            tiles = batch * ((oh + 1) // 2) * ((ow + 1) // 2)
            stage.tensor_ops += 2 * tiles * 16 * cin * cout
            # Débit FP32 exprimé avec deux opérations par FMA, une par addition Winograd.
            stage.scalar_ops += 2 * tiles * (32 * cin + 24 * cout)
            stage.bytes_moved += 2 * 16 * cin * cout
        else:
            sites = ih * iw if transposed else oh * ow
            stage.tensor_ops += 2 * batch * sites * prod(taps) * cin * cout
            stage.bytes_moved += 2 * prod(taps) * cin * cout
        stage.scalar_ops += batch * cout * oh * ow
        stage.bytes_moved += 2 * cout


def count_model(encoder, blocks, height, width, *, motion=False):
    def pixels(scale):
        return (height // scale) * (width // scale)

    # Trois images, quatre prises bilinéaires par pixel réduit. Les frontières
    # comportent les plans RGB, encodés et temps des trois grilles.
    scales = (16, 8, 4)
    samples = 9 * sum(pixels(scale) for scale in scales)
    encoded_reductions = 48 * sum(pixels(scale) for scale in scales[:2])
    fixed = sum(2 * 58 * pixels(scale) for scale in scales)
    front = Stage("réductions et encodage du trio", 2 * 4 * samples + fixed,
                  scalar_ops=4 * (samples + encoded_reductions))
    count_convolutions(front, encoder, (3, 3, height // 4, width // 4))
    stages = [front]
    for index, (scale, path) in enumerate(zip(scales, blocks, strict=True)):
        sites = pixels(scale)
        last = index == len(scales) - 1
        traffic = 2 * 58 * sites
        scalar = 0
        if index:
            # La colle appartient à l'étage qui la consomme. Seule Y précédente
            # traverse la frontière. Les warps relisent idéalement les plans fixes en L2.
            traffic += 2 * 52 * pixels(2 * scales[index - 1])
            scalar = sites * (13 * 12 + 2 * (2 * 12 + 12 + 19 * 8))
        if last:
            if motion:
                # La tête et le décodage s'arrêtent aux quatre plans de flot et au masque.
                traffic += 2 * 5 * pixels(1)
                scalar += 56 * pixels(1)
            else:
                # La tête et le recalage sont fusionnés, avec les neuf plans source
                # RGB lus et les trois plans de résultat écrits à la frontière.
                traffic += 2 * 12 * pixels(1)
                scalar += 140 * pixels(1)
        else:
            traffic += 2 * 52 * pixels(2 * scale)
        suffix = (" et sortie mouvement" if motion else " et recalage RGB") if last else ""
        stage = Stage(f"B{index}{suffix}", traffic, scalar)
        count_convolutions(stage, path, (1, 58 if index == 0 else 109, height // scale, width // scale),
                           rgb_tail=last)
        stages.append(stage)
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encodeur", type=Path)
    parser.add_argument("blocs", type=Path, nargs=3)
    parser.add_argument("--taille", choices=("1920x1088", "1280x768"), default="1920x1088")
    parser.add_argument("--mouvement", action="store_true", help="Arrêter la borne au flot et au masque")
    parser.add_argument("--ddr", type=float, default=0.25, help="Part du trafic logique supposée en DDR")
    parser.add_argument("--graphe-ms", type=float, nargs="+", default=())
    args = parser.parse_args()
    if not 0 <= args.ddr <= 1 or any(not 0 < ms < float("inf") for ms in args.graphe_ms):
        parser.error("Fraction DDR dans [0,1] et durées finies strictement positives attendues")
    width, height = map(int, args.taille.split("x"))
    stages = count_model(args.encodeur, args.blocs, height, width, motion=args.mouvement)
    print("Étage\tTensor (µs)\tFP32 (µs)\tL2 (µs)\tDDR (µs)\tBorne (µs)")
    bound = 0.0
    for stage in stages:
        times = stage.times(args.ddr)
        bound += max(times)
        costs = "\t".join(f"{value * 1e6:.2f}" for value in (*times, max(times)))
        print(f"{stage.name}\t{costs}")
    bound *= 1e3
    print(f"Borne optimiste {bound:.4f} ms · palier 90 % à {bound / 0.9:.4f} ms")
    for elapsed in args.graphe_ms:
        print(f"{elapsed:.4f} ms · {100 * bound / elapsed:.2f} % de cette borne")


if __name__ == "__main__":
    main()
