"""Prépare l’encodeur RIFE 4.25 en Slang et son témoin numérique sur processeur."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


MODEL_SHA = "de0fb71ae50fe082eb3903fd5cf752063dea5e9fd61e8bbf3c4577e11b877c9c"
STAGES = ("rgb", "middle", "middle", "head")


def load_weights(package):
    plan = json.loads((package / "plan.json").read_text())
    if plan["abi"] != 1 or plan["modele_sha256"] != MODEL_SHA:
        raise ValueError("Paquet de poids RIFE 4.25 attendu")
    result = []
    for i in range(4):
        arrays = []
        for label, dtype, shape in ((f"w{i}", "<f2", (9, 16, 16)), (f"b{i}", "<f4", (16,))):
            entry = plan["poids"][label]
            if tuple(entry["forme"]) != shape or entry["type"] != dtype:
                raise ValueError(f"Forme ou encodage inattendu pour {label}")
            data = np.fromfile(package / entry["fichier"], dtype=dtype).reshape(shape)
            if not np.isfinite(data).all():
                raise ValueError(f"Poids ou biais non finis dans {label}")
            arrays.append(data)
        filters, bias = arrays
        result.append((np.ascontiguousarray(filters.transpose(0, 2, 1)), bias))
    return result


def cpu_layer(image, weights, bias, stage):
    step = 2 if stage == "rgb" else 1
    height, width = image.shape[0] // step, image.shape[1] // step
    padded = np.pad(image.astype(np.float32), [(1, 1), (1, 1), (0, 0)])
    acc = np.zeros((height, width, 16), dtype=np.float32)
    for tap in range(9):
        y, x = divmod(tap, 3)
        pixel = padded[y:y + step * height:step, x:x + step * width:step]
        filter_tap = weights[tap, :, :pixel.shape[2]].T.astype(np.float32)
        acc += pixel @ filter_tap

    rounded = np.clip(acc + bias, -65504, 65504).astype("<f2")
    if stage != "head":
        return np.where(rounded < 0, rounded.astype(np.float32) * np.float32(0.2), rounded).astype("<f2")
    return np.ascontiguousarray(rounded.reshape(height, width, 2, 2, 4)
                               .transpose(0, 2, 1, 3, 4).reshape(2 * height, 2 * width, 4))


def compact_rgb_weights(weights):
    packed = np.zeros((16, 32), dtype="<f2")
    packed[:, :27] = weights[:, :, :3].transpose(1, 0, 2).reshape(16, 27)
    return packed


def cpu_rgb_k32(image, weights, bias):
    height, width = image.shape[0] // 2, image.shape[1] // 2
    padded = np.pad(image, ((1, 1), (1, 1), (0, 0)))
    operands = np.zeros((height, width, 32), dtype=np.float32)
    for tap in range(9):
        y, x = divmod(tap, 3)
        operands[:, :, 3 * tap:3 * tap + 3] = padded[y:y + 2 * height:2, x:x + 2 * width:2]
    rounded = np.clip(operands @ weights.T.astype(np.float32) + bias, -65504, 65504).astype("<f2")
    return np.where(rounded < 0, rounded.astype(np.float32) * np.float32(0.2), rounded).astype("<f2")


def compare(result, expected):
    if result.shape != expected.shape or not np.isfinite(result).all() or not np.isfinite(expected).all():
        raise ValueError("Sortie d'encodeur invalide")
    delta = result.astype(np.float32) - expected.astype(np.float32)
    return dict(valeurs=result.size, codes_differents=int(np.count_nonzero(result.view("<u2") != expected.view("<u2"))),
                rms=float(np.sqrt(np.mean(delta * delta, dtype=np.float64))), maximum=float(np.abs(delta).max()))


def write_reference(image, weights, folder, name):
    image.tofile(folder / f"{name}-rgb.f16")
    state = image.transpose(1, 2, 0)
    for i, (stage, (filters, bias)) in enumerate(zip(STAGES, weights, strict=True)):
        state = cpu_layer(state, filters, bias, stage)
        state.tofile(folder / f"{name}-reference-{i}.f16")
    return state


def assert_rgb_k32(image, reference, weights, bias):
    quality = compare(cpu_rgb_k32(image, weights, bias), reference)
    if quality["rms"] > 0.00001 or quality["maximum"] > 0.001:
        raise ValueError(f"Rangement K32 divergent: {quality}")
    return quality


def cpu_reference(fixture, weights, folder, rgb_k32):
    report = {}
    compact_checks = {}
    with np.load(fixture) as arrays:
        frames = arrays["frames"]
        if frames.ndim != 3 or frames.dtype != np.float16 or len(frames) < 6:
            raise ValueError("Deux images RGB FP16 en plans attendues")
        height, width = frames.shape[1:]
        if not height or not width or height % 2 or width % 2 or not np.isfinite(frames[:6]).all():
            raise ValueError("Les images doivent être finies et de dimensions paires non nulles")
        cases = {"a": frames[:3], "b": frames[3:6], "recadrage": frames[:3, :18, :62]}
        for name, image in cases.items():
            state = write_reference(image, weights, folder, name)
            if rgb_k32:
                reference = np.fromfile(folder / f"{name}-reference-0.f16", dtype="<f2")
                reference = reference.reshape(image.shape[1] // 2, image.shape[2] // 2, 16)
                compact_checks[name] = assert_rgb_k32(image.transpose(1, 2, 0), reference,
                                                      compact_rgb_weights(weights[0][0]), weights[0][1])
            if name == "recadrage":
                continue
            quality = compare(state, arrays[name])
            if quality["rms"] > 0.00035 or quality["maximum"] > 0.01:
                raise ValueError(f"Sortie CPU divergente face à ONNX sur l’image {name}: {quality}")
            report[name] = quality
    return {"forme": [height, width], "recadrage": list(cases["recadrage"].shape[1:]),
            "comparaison_onnx_cpu": report, "comparaison_rgb_k32_cpu": compact_checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poids", type=Path, help="Paquet de bench_encoder.py")
    parser.add_argument("fixture", type=Path, help="Paire RGB et caractéristiques ONNX CPU (NPZ)")
    parser.add_argument("sortie", type=Path)
    parser.add_argument("--slangc", default="slangc")
    parser.add_argument("--metal", action="store_true", help="Émettre aussi les trois sources MSL")
    parser.add_argument("--rgb-k32", action="store_true", help="Compacter les 27 prises RVB dans K32")
    args = parser.parse_args()

    source = Path(__file__).resolve().with_name("encoder.slang")
    args.sortie.mkdir(parents=True, exist_ok=True)
    weights = load_weights(args.poids)
    for i, (filters, bias) in enumerate(weights):
        packed = compact_rgb_weights(filters) if args.rgb_k32 and i == 0 else filters
        packed.tofile(args.sortie / f"w{i}.f16")
        bias.tofile(args.sortie / f"b{i}.f32")

    shaders = {}
    targets = [("spirv", "spv", 16)]
    if args.metal:
        targets.append(("metal", "metal", 8))
    for target, suffix, dim in targets:
        for stage, name in enumerate(("rgb", "middle", "head")):
            binary = args.sortie / f"{name}.{suffix}"
            options = ["-DRGB_K32=1"] if args.rgb_k32 and stage == 0 else []
            subprocess.run([args.slangc, source, "-entry", "main", "-target", target, "-O3", "-fp-mode", "precise",
                            f"-DENCODER_STAGE={stage}", f"-DMATRIX_DIM={dim}", *options, "-o", binary], check=True)
            if target == "spirv":
                subprocess.run(["spirv-val", "--target-env", "vulkan1.3", binary], check=True)
            shaders[binary.name] = hashlib.sha256(binary.read_bytes()).hexdigest()

    report = dict(modele_sha256=MODEL_SHA, shaders=shaders, grille_tuile=[32, 4], sous_groupe=32,
                  rgb_k32=args.rgb_k32)
    report.update(cpu_reference(args.fixture, weights, args.sortie, args.rgb_k32))
    (args.sortie / "rapport.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
