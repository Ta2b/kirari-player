"""Construit le SPAN Performance compact FP16 pour le lecteur Slang Vulkan."""

import argparse
import hashlib
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx.numpy_helper import to_array

from pack import pack


CHANNELS = 48
PIXELS = 960 * 540
MODELS = {
    "7b804d87320f37b7269d6e27796046fbd975e95e2aa1f65d5557f52a36282716",
    "72246eded3aab52f8d1a71613c0a1d900734b358d1820b62eb36f1ed376e1cf4",
}
BLOCK = [(3, CHANNELS, CHANNELS)] * 3 + [(1, CHANNELS, CHANNELS)]
LAYERS = [(3, 12, CHANNELS), *(BLOCK * 5), (1, 4 * CHANNELS, CHANNELS), (3, CHANNELS, 48)]


def launches(fuse_project):
    yield ("unshuffle", "X", "input16")
    yield ("stem", "input16", "w0", "b0", "stem")
    for block in range(5):
        i = 1 + 4 * block
        source = ("stem", "first")[block] if block < 2 else "state"
        dest = "first" if block == 0 else "state"
        yield ("relu", source, f"w{i}", f"b{i}", "a")
        yield ("relu", "a", f"w{i+1}", f"b{i+1}", "b")
        if block == 4 and fuse_project:
            yield ("fused_project", "b", "w_project", "b_project", source, "stem", "first", "a", "res")
        else:
            yield ("fused_gate", "b", f"w{i+2}", f"b{i+2}", source, f"w{i+3}", f"b{i+3}", dest)
    if not fuse_project:
        yield ("project", "stem", "state", "first", "a", "w21", "b21", "res")
    yield ("pixel", "res", "w22", "b22", "Y")


def convert(source, output, slangc, validator, *, fuse_project=False):
    model = hashlib.sha256(source.read_bytes()).hexdigest()
    if model not in MODELS:
        raise ValueError("Modèle ONNX officiel SPAN Performance non reconnu")
    graph = onnx.load(source, load_external_data=False).graph
    initializers = {tensor.name: to_array(tensor) for tensor in graph.initializer}
    convolutions = [node for node in graph.node if node.op_type == "Conv"]
    output.mkdir()
    plan = [["span-slang-v1", "1920", "1080", model]]
    plan += [["buffer", name, str(2 * PIXELS * channels), "-"] for name, channels in (
        ("X", 12), ("Y", 48), ("input16", 16), ("stem", 48), ("first", 48), ("state", 48),
        ("a", 48), ("b", 48), ("res", 48),
    )]
    merged = {"w": bytearray(), "b": bytearray()}
    for i, (node, (taps, ci, co)) in enumerate(zip(convolutions, LAYERS, strict=True)):
        weights, bias = (initializers[name] for name in node.input[1:])
        if weights.shape != (co, ci, taps, taps) or bias.shape != (co,):
            raise ValueError(f"Forme ONNX inattendue pour {node.name}")
        weights = weights.transpose(0, 2, 3, 1).astype("<f2")
        if i == 0:
            weights = np.pad(weights, ((0, 0), (0, 0), (0, 0), (0, 4)))
        for tag, values in (("w", weights), ("b", bias.astype("<f4"))):
            name = f"{tag}{i}"
            filename = f"{name}.bin"
            data = values.tobytes()
            if tag == "w" and 0 < i < 21 and taps == 3:
                data = pack(data, winograd=True, colonne=True, channels=CHANNELS)
            if fuse_project and 19 <= i <= 21:
                merged[tag].extend(data)
                continue
            (output / filename).write_bytes(data)
            plan.append(["buffer", name, str(len(data)), filename])
    if fuse_project:
        for tag, data in merged.items():
            name = f"{tag}_project"
            filename = f"{name}.bin"
            (output / filename).write_bytes(data)
            plan.append(["buffer", name, str(len(data)), filename])

    directory = Path(__file__).resolve().parent
    edges = directory.parent / "slang_span" / "edges.slang"
    point = directory.parent / "slang_span" / "point.slang"
    body = directory / "c64_winograd.slang"
    body_defines = ("COLUMN_MAJOR=1", "STREAM_HALO=1", "CHANNEL_GROUPS=3")
    project = ("project", point, (8100, 1), ("PROJECT=1",))
    if fuse_project:
        project = ("fused_project", body, (30, 135),
                   (*body_defines, "BODY_RELU=0", "BODY_GATE=1", "BODY_PROJECT=1"))
    for name, shader, grid, defines in (
        ("unshuffle", edges, (4050, 1), ("UNSHUFFLE=1",)),
        ("stem", edges, (60, 135), ()),
        ("relu", body, (30, 135), (*body_defines, "BODY_RELU=1")),
        ("fused_gate", body, (30, 135), (*body_defines, "BODY_RELU=0", "BODY_GATE=1")),
        project,
        ("pixel", edges, (60, 135), ("PIXEL=1",)),
    ):
        filename = f"{name}.spv"
        path = output / filename
        flags = [f"-D{key}" for key in (f"CHANNELS={CHANNELS}", *defines)]
        subprocess.run([slangc, shader, "-target", "spirv", "-entry", "main", "-O3", *flags, "-o", path],
                       check=True)
        subprocess.run([validator, "--target-env", "vulkan1.3", path], check=True)
        plan.append(["kernel", name, filename, *map(str, grid)])
    plan.extend(["launch", *row] for row in launches(fuse_project))
    (output / "plan.tsv").write_text("".join("\t".join(row) + "\n" for row in plan),
                                     encoding="ascii", newline="\n")
    sums = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
            for path in sorted(output.iterdir())]
    (output / "SHA256SUMS").write_text("".join(sums), encoding="ascii", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Modèle ONNX SPAN Performance FP16")
    parser.add_argument("sortie", type=Path)
    parser.add_argument("--slangc", default="slangc")
    parser.add_argument("--spirv-val", default="spirv-val")
    parser.add_argument("--fuse-project", action="store_true",
                        help="Calculer la dernière porte et la projection dans le même shader")
    args = parser.parse_args()
    convert(args.source, args.sortie, args.slangc, args.spirv_val, fuse_project=args.fuse_project)
