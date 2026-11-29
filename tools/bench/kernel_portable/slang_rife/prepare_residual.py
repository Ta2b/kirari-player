"""Prépare le premier résidu C192 de RIFE 4.25 depuis l’ONNX officiel et une paire réelle."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.utils import Extractor
import onnxruntime as ort

from prepare import MODEL_SHA, compare


CHANNELS = 192
LAYER = "block0.convblock.0"
PREFIX = "/block0/convblock/convblock.0"


def parameters(model, name):
    nodes = {node.name: node for node in model.graph.node}
    arrays = {value.name: value for value in model.graph.initializer}
    conv, mul, add, relu = (nodes[f"{PREFIX}/{part}"] for part in ("conv/Conv", "Mul", "Add", "relu/LeakyRelu"))
    geometry = {"dilations": [1, 1], "group": 1, "kernel_shape": [3, 3], "pads": [1, 1, 1, 1], "strides": [1, 1]}
    if (conv.op_type != "Conv" or {a.name: helper.get_attribute_value(a) for a in conv.attribute} != geometry
            or list(conv.input[1:]) != [LAYER + ".conv.weight", LAYER + ".conv.bias"]
            or mul.op_type != "Mul" or set(mul.input) != {conv.output[0], LAYER + ".beta"}
            or add.op_type != "Add" or set(add.input) != {conv.input[0], mul.output[0]}
            or relu.op_type != "LeakyRelu" or list(relu.input) != [add.output[0]]
            or [attribute.name for attribute in relu.attribute] != ["alpha"]):
        raise ValueError(f"Géométrie ou épilogue du premier résidu {name} incompatibles")
    conv_w, conv_b, beta = (numpy_helper.to_array(arrays[LAYER + tag])
                            for tag in (".conv.weight", ".conv.bias", ".beta"))
    if (conv_w.shape != (CHANNELS, CHANNELS, 3, 3) or conv_b.shape != (CHANNELS,) or beta.size != CHANNELS
            or any(x.dtype != np.float16 or not np.isfinite(x).all() for x in (conv_w, conv_b, beta))):
        raise ValueError("Poids, biais et bêta C192 FP16 attendus")
    scales = beta.reshape(CHANNELS).astype(np.float32)
    folded = (conv_w * scales[:, None, None, None]).astype("<f2")
    weights = np.ascontiguousarray(folded.transpose(2, 3, 0, 1)).reshape(9, CHANNELS, CHANNELS)
    bias = (conv_b * scales).astype("<f4")
    slope = np.full(CHANNELS, helper.get_attribute_value(relu.attribute[0]), dtype="<f4")
    return (weights, bias, slope), conv.input[0], relu.output[0]


def cpu_residual(data, weights, bias, slope):
    h, w, _ = data.shape
    padded = np.pad(data.astype(np.float32), [(1, 1), (1, 1), (0, 0)])
    sums = np.zeros((h, w, CHANNELS), dtype=np.float32)
    for tap in range(9):
        y, x = divmod(tap, 3)
        sums += padded[y:y + h, x:x + w] @ weights[tap].T.astype(np.float32)
    rounded = np.clip(sums + bias, -65504, 65504).astype("<f2")
    summed = rounded.astype(np.float32) + data
    active = np.where(summed < 0.0, summed * slope, summed)
    return np.clip(active, -65504, 65504).astype("<f2")


def verify_peer(package, params):
    for (name, dtype, shape, expected) in (
            ("w", "<f2", (9, CHANNELS, CHANNELS), params[0].transpose(0, 2, 1)),
            ("b", "<f4", (CHANNELS,), params[1]), ("s", "<f4", (CHANNELS,), params[2])):
        peer = np.fromfile(package / f"b0_residual_{name}.bin", count=expected.size, dtype=dtype).reshape(shape)
        if peer.tobytes() != expected.tobytes():
            raise ValueError(f"Le paquet du témoin a des paramètres différents : {name}")


def make_fixture(model, fixture, params, input_name, output_name, folder):
    with np.load(fixture) as pair:
        rgb = pair["frames"]
    if rgb.ndim != 4 or rgb.shape[:2] != (1, 11) or rgb.dtype != np.float16:
        raise ValueError("Entrée ONNX RIFE avec onze plans FP16 attendue")
    for name in (input_name, output_name):
        model.graph.value_info.append(helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1, CHANNELS, "h", "w"]))
    partial = Extractor(model).extract_model([model.graph.input[0].name], [input_name, output_name])
    layer = Extractor(model).extract_model([input_name], [output_name])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(partial.SerializeToString(), providers=providers, sess_options=options)
    source, output = session.run([input_name, output_name], {model.graph.input[0].name: rgb})
    crop = np.ascontiguousarray(source[:, :, 2:5, 3:20])
    check = ort.InferenceSession(layer.SerializeToString(), providers=providers, sess_options=options)
    crop_out, = check.run([output_name], {input_name: crop})

    report = {}
    for name, source, oracle in (("scene", source, output), ("recadrage", crop, crop_out)):
        source = np.ascontiguousarray(source[0].transpose(1, 2, 0))
        oracle = oracle[0].transpose(1, 2, 0)
        folded = cpu_residual(source, *params)
        quality = compare(folded, oracle)
        if quality["rms"] > 0.00035 or quality["maximum"] > 0.005:
            raise ValueError(f"Écart du bêta replié face à l'ONNX CPU : {quality}")
        source.tofile(folder / f"{name}-x.f16")
        folded.tofile(folder / f"{name}-reference.f16")
        oracle.tofile(folder / f"{name}-onnx.f16")
        report[name] = dict(forme=list(source.shape), erreur_onnx=quality)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("sortie", type=Path)
    parser.add_argument("--temoin", type=Path, help="Paquet Triton B0 pour vérification des poids")
    parser.add_argument("--slangc", default="slangc")
    args = parser.parse_args()
    with args.onnx.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    if digest != MODEL_SHA:
        raise ValueError("Le modèle FP16 RIFE 4.25 officiel est requis")
    model = onnx.load(args.onnx)
    params, input_name, output_name = parameters(model, args.onnx)
    if args.temoin:
        verify_peer(args.temoin, params)
    args.sortie.mkdir(parents=True, exist_ok=True)
    for name, array in zip(("w.f16", "b.f32", "slope.f32"), params, strict=True):
        array.tofile(args.sortie / name)
    binary = args.sortie / "residual.spv"
    source = Path(__file__).resolve().with_name("residual_c192.slang")
    subprocess.run([args.slangc, source, "-entry", "main", "-target", "spirv", "-O3", "-fp-mode", "precise",
                    "-o", binary], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", binary], check=True)
    cases = make_fixture(model, args.fixture, params, input_name, output_name, args.sortie)
    report = dict(modele_sha256=digest, calage_poids_triton=bool(args.temoin), cas=cases)
    (args.sortie / "rapport.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
