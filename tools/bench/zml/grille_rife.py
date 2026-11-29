#!/usr/bin/env python3
"""Spécialise les plans de maillage d'un RIFE FP16 livré à la géométrie rembourrée du banc."""

import argparse
import hashlib
import struct
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


WIDTHS = {
    "rife_v4.22_lite.onnx": (96, 64, 32, 16),
    "rife_v4.25.onnx": (96, 64, 48, 32, 16),
}
PREFIX = "kirari_rife_grid/"


def mesh_axis(length):
    """Rejoue rife_constants.comp avec trois opérations float32 distinctes, puis un store FP16."""
    i = np.arange(length, dtype=np.float32)
    denominator = np.float32(length - 1)
    twice_i = np.multiply(np.float32(2), i, dtype=np.float32)
    fraction = np.divide(twice_i, denominator, dtype=np.float32)
    mesh = np.subtract(fraction, np.float32(1), dtype=np.float32).astype("<f2")
    step = np.asarray(np.divide(np.float32(2), denominator, dtype=np.float32), dtype="<f2")

    # Vérification indépendante de chaque mot du maillage horizontal ou vertical.
    # struct utilise l'arrondi au pair IEEE 754 pour la conversion FP16.
    f32 = struct.Struct("<f")
    f16 = struct.Struct("<e")

    def rounded(x):
        return f32.unpack(f32.pack(x))[0]

    n = rounded(length - 1)
    words = bytearray(f16.size * length)
    for pos in range(length):
        numerator = rounded(2 * rounded(pos))
        value = rounded(rounded(numerator / n) - 1)
        f16.pack_into(words, f16.size * pos, value)
    if mesh.tobytes() != words or step.tobytes() != f16.pack(rounded(2 / n)):
        raise ValueError(f"les mots FP16 de l'axe de {length} pixels diffèrent de la référence scalaire")
    return mesh, step


def check_source(model, filename, height, width):
    """Reconnaît l'entrée vs-mlrt et les largeurs de l'encodeur et de chaque bloc IFNet."""
    graph = model.graph
    for io, channels, name in [(graph.input, 11, "input"), (graph.output, 3, "output")]:
        if len(io) != 1 or io[0].name != name or io[0].type.tensor_type.elem_type != TensorProto.FLOAT16:
            raise ValueError(f"{filename} : {name} FP16 de l'export attendu absent")
        dims = [dim.dim_value if dim.HasField("dim_value") else -1 for dim in io[0].type.tensor_type.shape.dim]
        if len(dims) != 4 or dims[:2] != [1, channels] or dims[2] not in (-1, height) or dims[3] not in (-1, width):
            raise ValueError(f"{filename} : forme inattendue pour {name} {dims}")

    if any(t.data_location == TensorProto.EXTERNAL for t in graph.initializer):
        raise ValueError(f"{filename} : l'export doit contenir ses poids")
    weights = {t.name: t for t in graph.initializer}
    affines = {(n.op_type, n.input[1]) for n in graph.node if not n.domain and n.op_type in ("Conv", "ConvTranspose") and len(n.input) > 1}
    widths = WIDTHS[filename]
    expected = [("ConvTranspose", "encode.cnn3.weight", [16, 4, 4, 4])]
    for i, size in enumerate(widths):
        expected.append(("Conv", f"block{i}.conv0.0.0.weight", [size, 28 if i else 15, 3, 3]))
        expected.append(("ConvTranspose", f"block{i}.lastconv.0.weight", [size * 2, 52, 4, 4]))
    heads = {w for op, w in affines if op == "ConvTranspose" and w.startswith("block") and w.endswith(".lastconv.0.weight")}
    if heads != {w for op, w, _ in expected if w.startswith("block") and op == "ConvTranspose"}:
        raise ValueError(f"{filename} : têtes IFNet inattendues")
    for op, w, shape in expected:
        if (op, w) not in affines or w not in weights or list(weights[w].dims) != shape or weights[w].data_type != TensorProto.FLOAT16:
            raise ValueError(f"{filename} : {op} et poids FP16 {w}{shape} attendus")

    (split,) = [n for n in graph.node if "input" in n.input]
    attrs = {a.name: helper.get_attribute_value(a) for a in split.attribute}
    if split.domain or split.op_type != "Split" or len(split.input) != 2 or split.input[0] != "input" or len(split.output) != 4 or attrs.get("axis") != 1:
        raise ValueError(f"{filename} : Split initial des plans absent")
    sizes = weights.get(split.input[1])
    if sizes is None:
        (constant,) = [n for n in graph.node if split.input[1] in n.output]
        if constant.domain or constant.op_type != "Constant":
            raise ValueError(f"{filename} : tailles variables pour le Split initial")
        sizes = next((a.t for a in constant.attribute if a.name == "value"), None)
    if sizes is None or numpy_helper.to_array(sizes).tolist() != [6, 1, 2, 2]:
        raise ValueError(f"{filename} : répartition RGB/t/maillage/pas inconnue")
    names = {name for n in graph.node for name in (n.name, *n.input, *n.output)} | weights.keys()
    if any(name.startswith(PREFIX) for name in names):
        raise ValueError(f"{filename} : préfixe du maillage déjà utilisé")
    return split


def derived(path, height, width, axes):
    raw = path.read_bytes()
    model = onnx.load_model_from_string(raw)
    graph = model.graph
    split = check_source(model, path.name, height, width)
    x, y, step_x, step_y = axes
    constants = {
        "x": x, "y": y, "dx": step_x, "dy": step_y,
        "vertical_shape": np.asarray([1, 1, height, 1], np.int64),
        "plane_shape": np.asarray([1, 1, height, width], np.int64),
    }
    graph.initializer.extend(numpy_helper.from_array(data, PREFIX + name) for name, data in constants.items())
    nodes = []

    def add(op, inputs, out, **attrs):
        nodes.append(helper.make_node(op, inputs, [PREFIX + out], name=PREFIX + op + "_" + out, **attrs))
        return PREFIX + out

    vertical = add("Reshape", [PREFIX + "y", PREFIX + "vertical_shape"], "vertical")
    sources = [PREFIX + "x", vertical, PREFIX + "dx", PREFIX + "dy"]
    planes = [add("Expand", [src, PREFIX + "plane_shape"], name)
              for src, name in zip(sources, ("mesh_x", "mesh_y", "step_x", "step_y"), strict=True)]
    split.input[0] = add("Concat", ["input", *planes], "eleven_planes", axis=1)
    for n in reversed(nodes):
        graph.node.insert(0, n)
    for value, channels in [(graph.input[0], 7), (graph.output[0], 3)]:
        dims = value.type.tensor_type.shape.dim
        for dim, size in zip(dims, (1, channels, height, width), strict=True):
            dim.dim_value = size

    meta = {p.key: p.value for p in model.metadata_props}
    meta.update({"kirari.rife.source_sha256": hashlib.sha256(raw).hexdigest(),
                 "kirari.rife.grid": f"rife_constants.comp FP32->FP16 {width}x{height}"})
    helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def initializers_sha256(tensors):
    """Empreinte commune aux deux modèles, couvrant les poids, leurs noms, formes et types."""
    digest = hashlib.sha256()
    for t in sorted(tensors, key=lambda t: t.name):
        blob = t.SerializeToString(deterministic=True)
        digest.update(struct.pack("<Q", len(blob)))
        digest.update(blob)
    return digest.hexdigest()


def verify_for_bench(path, source):
    """Vérifie le fichier effectivement fourni au banc et le compare à l'export source."""
    if source.name != path.name or path.name not in WIDTHS:
        raise ValueError(f"{path} : export de référence de même nom requis")
    candidate = path.read_bytes()
    grid_model = onnx.load_model_from_string(candidate)
    source_bytes = source.read_bytes()
    original = onnx.load_model_from_string(source_bytes)
    ins = grid_model.graph.input
    if len(ins) != 1 or ins[0].name != "input" or ins[0].type.tensor_type.elem_type != TensorProto.FLOAT16:
        raise ValueError(f"{path} : une seule entrée FP16 attendue")
    shape = [d.dim_value for d in ins[0].type.tensor_type.shape.dim]
    if len(shape) != 4 or shape[:2] != [1, 7] or not valid_size(shape[2], shape[3]):
        raise ValueError(f"{path} : entrée RIFE à sept plans fixes attendue")
    original_sha = initializers_sha256(original.graph.initializer)
    grid_sha = initializers_sha256(t for t in grid_model.graph.initializer if not t.name.startswith(PREFIX))
    if original_sha != grid_sha:
        raise ValueError(f"{path} : SHA-256 des poids différent de {source}")
    height, width = shape[2:]
    x, dx = mesh_axis(width)
    y, dy = mesh_axis(height)
    if candidate != derived(source, height, width, (x, y, dx, dy)):
        raise ValueError(f"{path} : le graphe ou son maillage diffère de la dérivation de {source}")
    return {"source": str(source), "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "poids_sha256": original_sha, "entree": shape}


def valid_size(height, width):
    return min(width, height) >= 64 and width % 64 == height % 64 == 0 and 11 * width * height <= 2**32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, type=Path)
    parser.add_argument("--height", required=True, type=int, help="hauteur RIFE après padding")
    parser.add_argument("--width", required=True, type=int, help="largeur RIFE après padding")
    parser.add_argument("--out", required=True, type=Path, help="nouveau répertoire pour les fichiers dérivés")
    args = parser.parse_args()
    if not valid_size(args.height, args.width):
        parser.error("dimensions rembourrées attendues, multiples de 64 dans l'espace d'indexation uint32")
    names = [p.name for p in args.models]
    if len(set(names)) != len(names) or not set(names) <= WIDTHS.keys():
        parser.error("fournir une seule fois chacun des modèles souhaités parmi " + ", ".join(WIDTHS))
    if args.out.exists() or args.out.is_symlink():
        parser.error(f"chemin de destination déjà utilisé : {args.out}")
    try:
        x, dx = mesh_axis(args.width)
        y, dy = mesh_axis(args.height)
        # Tous les modèles demandés doivent être reconnus avant de créer le répertoire.
        result = {p.name: derived(p, args.height, args.width, (x, y, dx, dy)) for p in args.models}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
            stage = Path(temp) / "models"
            stage.mkdir()
            for name, data in result.items():
                (stage / name).write_bytes(data)
            stage.rename(args.out)
    except (ValueError, OSError, onnx.checker.ValidationError) as err:
        parser.error(str(err))
    for name in result:
        print(args.out / name)


if __name__ == "__main__":
    main()
