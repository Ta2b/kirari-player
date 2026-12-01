#!/usr/bin/env python3
"""Prépare et contrôle la parité C1/C2 sans ouvrir d'appareil Vulkan."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[4]
UPGRADE = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
MODELS = UPGRADE / "cert-exact-stage/stage/models/onnx"
FRAME = ROOT / "build/chantier-nvidia/lot0-span-release-abba/input.f16"
FRAME_SHA = "8c8b55645d1aec50a10d960b8f278f20fe2bfbbdf3ffc3eeef58cca7c41d137f"
MODEL_SPECS = {
    64: ("Balanced_SPANF3_b8f64", "b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c"),
    48: ("Performance_SPANF3_b5f48", "7b804d87320f37b7269d6e27796046fbd975e95e2aa1f65d5557f52a36282716"),
}
PROFILES = ("a32", "a16")
FLOAT16 = np.dtype("<f2")
FLOAT32 = np.dtype("<f4")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_array(directory, name, data, dtype):
    path = directory / name
    np.ascontiguousarray(data, dtype=dtype).tofile(path)
    return digest(path)


def model_cases(channels, crop):
    variant, expected_sha = MODEL_SPECS[channels]
    path = MODELS / f"2x_AnimeJaNai_HD_V3.1_{variant}_unshuffle_fp16.onnx"
    require(digest(path) == expected_sha, f"empreinte du modèle C{channels}")
    model = onnx.load(path)
    nodes = list(model.graph.node)
    values = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    names = [f"/block_1/c{i}_r/eval_conv/Conv" for i in (1, 2)]
    layers = [next(node for node in nodes if node.name == name) for name in names]
    relu = [next(node for node in nodes if node.op_type == "Relu" and node.input[0] == layer.output[0])
            for layer in layers]
    for layer in layers:
        attrs = {a.name: helper.get_attribute_value(a) for a in layer.attribute}
        require(layer.op_type == "Conv" and len(layer.input) == 3 and attrs == {
            "auto_pad": b"NOTSET", "dilations": [1, 1], "group": 1,
            "kernel_shape": [3, 3], "pads": [1, 1, 1, 1], "strides": [1, 1],
        }, "contrat Conv3×3 SPAN")
    require(layers[1].input[0] == relu[0].output[0], "C2 doit lire ReLU(C1)")

    # Préfixe ONNX original, seules les constantes FP16 sont promues en FP32.
    prefix = nodes[:nodes.index(relu[0]) + 1]
    initializers = []
    for name in sorted({name for node in prefix for name in node.input} & values.keys()):
        data = values[name]
        if data.dtype == FLOAT16:
            data = data.astype(FLOAT32)
        initializers.append(numpy_helper.from_array(data, name))
    op_input = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, *crop.shape[2:]])
    op_outputs = [helper.make_tensor_value_info(layer.input[0], TensorProto.FLOAT, [1, channels, None, None])
                  for layer in layers]
    graph = helper.make_graph(prefix, "span_c1_c2_input", [op_input], op_outputs, initializers)
    submodel = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(submodel)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(submodel.SerializeToString(), options, providers=["CPUExecutionProvider"])
    activations = session.run(None, {"input": crop})
    for i, layer in enumerate(layers):
        weights = values[layer.input[1]]
        bias = values[layer.input[2]]
        require(weights.shape == (channels, channels, 3, 3) and weights.dtype == FLOAT16
                and bias.shape == (channels,) and bias.dtype == FLOAT16, "rang des constantes SPAN")
        x = activations[i][0].transpose(1, 2, 0).astype(FLOAT16)
        yield i + 1, layer.name, x, weights, bias


def pack_weights(weights):
    """Même G que CUDA, rang Vulkan [dx, transformée, cin, cout], moitié IEEE RTNE."""
    w0, w1, w2 = (weights[:, :, y, :].astype(np.float64) for y in range(3))
    transformed = np.stack((w0, 0.5 * (w0 + w1 + w2), 0.5 * (w0 - w1 + w2), w2))
    return np.ascontiguousarray(transformed.transpose(3, 0, 2, 1), dtype=FLOAT16)


def direct(x, weights, bias):
    """Oracle indépendant OIHW, Conv directe FP64, zéro, biais, ReLU."""
    height, width, _ = x.shape
    padded = np.pad(x.astype(np.float64), ((1, 1), (1, 1), (0, 0)))
    result = np.zeros(x.shape, dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            result += padded[dy:dy + height, dx:dx + width] @ weights[:, :, dy, dx].astype(np.float64).T
    return np.maximum(result + bias, 0)


def staged(x, weights, bias, acc16):
    """Émulation de l'ABI des tuiles. Arrondi à chaque produit matrice supposé pour a16."""
    height, width, channels = x.shape
    output = np.full(x.shape, np.nan, dtype=FLOAT16)
    padded = np.pad(x, ((1, 5), (1, 33), (0, 0)))
    for y0 in range(0, height, 4):
        for x0 in range(0, width, 32):
            halo = padded[y0:y0 + 6, x0:x0 + 34]
            for y in range(0, min(height - y0, 4), 2):
                for x_offset in range(0, min(width - x0, 32), 16):
                    sums = np.zeros((4, 16, channels), dtype=FLOAT32)
                    for dx in range(3):
                        for ci in range(0, channels, 16):
                            d0, d1, d2, d3 = halo[y:y + 4, x_offset + dx:x_offset + dx + 16, ci:ci + 16]
                            planes = np.stack((d0 - d2, d1 + d2, d2 - d1, d1 - d3))
                            sums += planes.astype(FLOAT32) @ weights[dx, :, ci:ci + 16].astype(FLOAT32)
                            if acc16:
                                sums = sums.astype(FLOAT16).astype(FLOAT32)
                    if acc16:
                        sums = np.nan_to_num(sums, nan=0.0, posinf=65504.0, neginf=-65504.0)
                    m0, m1, m2, m3 = sums
                    for row, values in enumerate(((m0 + m1) + m2, (m1 - m2) - m3)):
                        if y0 + y + row < height:
                            if acc16:
                                values = np.clip(values, -65504, 65504).astype(FLOAT16).astype(FLOAT32)
                            width_left = min(16, width - x0 - x_offset)
                            start = x0 + x_offset
                            output[y0 + y + row, start:start + width_left] = np.clip(values + bias, 0, 65504)[:width_left]
    require(np.isfinite(output).all(), "sortie CPU incomplète ou non finie")
    return output


def metrics(candidate, reference):
    require(candidate.shape == reference.shape and np.isfinite(candidate).all(), "sortie incomplète ou non finie")
    diff = candidate.astype(np.float64) - reference
    absolute = np.abs(diff)
    return {"max": float(absolute.max()), "p99": float(np.quantile(absolute, 0.99)),
            "rms": float(np.sqrt(np.mean(diff * diff)))}


def bounds(candidate, reference):
    peak = float(np.max(np.abs(reference)))
    quantum = float(np.spacing(np.float16(max(1, peak))))
    return {"max": candidate["max"] * 1.1 + 4 * quantum,
            "p99": candidate["p99"] * 1.1 + quantum,
            "rms": candidate["rms"] * 1.1 + quantum}


def prepare(directory):
    require(digest(FRAME) == FRAME_SHA, "empreinte du recadrage source")
    frame = np.memmap(FRAME, mode="r", shape=(1, 3, 1080, 1920), dtype=FLOAT16)
    crop = frame[:, :, 320:338, 768:902].astype(FLOAT32)
    rng = np.random.default_rng(20261130)
    entries = []
    for channels in MODEL_SPECS:
        for layer, name, real, w, b in model_cases(channels, crop):
            require(real.shape == (9, 67, channels), "dimensions du préfixe ONNX")
            packed = pack_weights(w)
            require(np.array_equal(packed[:, 0], w[:, :, 0, :].transpose(2, 1, 0))
                    and np.array_equal(packed[:, 3], w[:, :, 2, :].transpose(2, 1, 0)), "ordre des poids")
            cases = [("capture", real)]
            if layer == 1:
                cases += [(kind, rng.uniform(-1, 1, (*shape, channels)).astype(FLOAT16))
                          for kind, shape in (("pixel", (1, 1)), ("tuile", (4, 32)))]
            for kind, x in cases:
                case_name = f"c{channels}-layer{layer}-{kind}"
                case_dir = directory / case_name
                case_dir.mkdir(parents=True, exist_ok=True)
                reference = direct(x, w, b).astype(FLOAT32)
                hashes = {
                    "input.f16": write_array(case_dir, "input.f16", x, FLOAT16),
                    "weights.f16": write_array(case_dir, "weights.f16", packed, FLOAT16),
                    "bias.f32": write_array(case_dir, "bias.f32", b, FLOAT32),
                    "direct.f32": write_array(case_dir, "direct.f32", reference, FLOAT32),
                }
                tested = {}
                for precision in PROFILES:
                    result = staged(x, packed, b, precision == "a16")
                    error = metrics(result, reference)
                    max_ratio = 0.009 if precision == "a32" else 0.02
                    require(error["max"] <= max_ratio * max(1.0, float(reference.max())),
                            f"erreur CPU anormale {case_name} {precision}: {error}")
                    tested[precision] = {"cpu_vs_direct": error, "gpu_vs_direct_limits": bounds(error, reference)}
                entries.append({"case": case_name, "conv": name, "shape_hwc": list(x.shape),
                                "files_sha256": hashes, "profiles": tested})
    manifest = {"source_frame_sha256": FRAME_SHA, "model_sha256": {c: p[1] for c, p in MODEL_SPECS.items()},
                "crop_nchw_yx": [[320, 338], [768, 902]], "cases": entries}
    (directory / "parity.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"CPU PASS, {len(entries)} cas × {len(PROFILES)} précisions")


def compare(directory, case_name, profile, observed):
    manifest = json.loads((directory / "parity.json").read_text())
    entry = next(entry for entry in manifest["cases"] if entry["case"] == case_name)
    case_dir = directory / case_name
    for file, expected in entry["files_sha256"].items():
        require(digest(case_dir / file) == expected, f"fixture modifiée {file}")
    dims = entry["shape_hwc"]
    reference = np.fromfile(case_dir / "direct.f32", dtype=FLOAT32).reshape(dims)
    data = np.fromfile(observed, dtype=FLOAT16).reshape(dims)
    measured = metrics(data, reference)
    limits = entry["profiles"][profile]["gpu_vs_direct_limits"]
    passed = all(measured[key] <= limits[key] for key in limits)
    print(json.dumps({"case": case_name, "profile": profile, "observed_sha256": digest(observed),
                      "vs_direct": measured, "limits": limits, "passed": passed}, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("case")
    compare_parser.add_argument("profile", choices=PROFILES)
    compare_parser.add_argument("observed", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.directory)
    else:
        raise SystemExit(compare(args.directory, args.case, args.profile, args.observed))
