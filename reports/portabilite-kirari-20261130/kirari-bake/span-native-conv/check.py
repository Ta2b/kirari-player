"""Oracle scalaire du C1/ReLU vertical C64, et préparation des poids packés CUDA."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import onnx
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "span-native-glue"))
from verify_cpu import RGB_SHA, SOURCE_SHA, actual, affine_1x1, fixed_sum, half_boundary, sha, stored

C = 64
WIDTH, HEIGHT = 35, 13
NODE = "/block_1/c1_r/eval_conv/Conv"


def transform(weight):
    g = np.array([[1, 0, 0], [.5, .5, .5], [.5, -.5, .5], [0, 0, 1]], dtype=np.float64)
    return np.einsum("pr,oirx->xpio", g, weight.astype(np.float64)).astype(np.float32).astype("<f2")


def cuda_pack(weight):
    """Itérer les registres et stocker les paires K, indépendamment du décodage Slang."""
    words = []
    bits = weight.view("<u2")
    cin = bits.shape[-2]
    for tap in bits.reshape(-1, cin, C):
        for kc in range(cin // 16):
            for npair in range(4):
                for lane in range(32):
                    k = kc * 16 + (lane % 4) * 2
                    for column in range(2):
                        co = (2 * npair + column) * 8 + lane // 4
                        for ci in (k, k + 8):
                            words.append(int(tap[ci, co]) | (int(tap[ci + 1, co]) << 16))
    return np.array(words, dtype="<u4")


def oracle(stem, weight, bias):
    padded = np.pad(stem.astype(np.float32), ((1, 2), (1, 1), (0, 0)))
    pairs = (HEIGHT + 1) // 2
    acc = np.zeros((4, pairs, WIDTH, C), dtype=np.float32)
    for dx in range(3):
        data = padded[:, dx:dx + WIDTH]
        a, b, c, d = (data[dy:dy + 2 * pairs:2] for dy in range(4))
        for point, v in enumerate((a - c, b + c, c - b, b - d)):
            acc[point] = affine_1x1(half_boundary(v), weight[dx, point].astype(np.float32), acc[point])
    a, b, c, d = fixed_sum(acc)
    inverse = np.empty((pairs * 2, WIDTH, C), dtype=np.float32)
    inverse[0::2] = (a + b) + c
    inverse[1::2] = (b - c) - d
    return stored(np.fmax(stored(inverse[:HEIGHT]) + bias, 0)).astype("<f2")


def stem_oracle(rgb, weight, bias):
    unshuffle = rgb.reshape(3, HEIGHT, 2, WIDTH, 2).transpose(1, 3, 0, 2, 4)
    channels = np.pad(unshuffle.reshape(HEIGHT, WIDTH, 12).astype(np.float32), ((1, 1), (1, 1), (0, 4)))
    acc = np.zeros((HEIGHT, WIDTH, C), dtype=np.float32)
    for tap, matrix in enumerate(weight):
        dy, dx = divmod(tap, 3)
        source = channels[dy:dy + HEIGHT, dx:dx + WIDTH]
        for ci in range(16):
            acc += source[..., ci, None] * matrix[ci].astype(np.float32)
        acc = half_boundary(acc)
    return stored(fixed_sum(acc) + bias).astype("<f2")


def fixture(root, name, replay, source, raw_weight, bias, rows, word, stem=False):
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = rows
    (out / "params.bin").write_bytes(struct.pack("<5I", WIDTH, HEIGHT, lo, hi, word is not None))
    if stem:
        raw_weight = np.pad(raw_weight, ((0, 0), (0, 4), (0, 0), (0, 0)))
        weight = raw_weight.transpose(2, 3, 1, 0).reshape(9, 16, C).astype("<f2")
    else:
        weight = transform(raw_weight)
    seeds = np.full((HEIGHT, WIDTH, C), -946.0, dtype="<f2")
    expected = seeds.copy()
    active = np.zeros((HEIGHT, WIDTH), dtype=bool)
    active[lo:hi] = True
    if word is not None:
        yy, xx = np.indices(active.shape)
        tile = np.maximum(yy - lo if stem else yy, 0) // 8 * ((WIDTH + 31) // 32) + xx // 32
        active &= (word >> tile) & 1 != 0
    predict = stem_oracle if stem else oracle
    expected[active] = predict(source, weight, bias)[active]
    packed = cuda_pack(weight)
    source.tofile(out / ("rgb.f16" if stem else "stem.f16"))
    seeds.tofile(out / "seed.f16")
    raw_weight.transpose(0, 2, 3, 1).astype("<f2").tofile(out / "weight-cuda-source.f16")
    packed.tofile(out / "weights.u32")
    bias.astype("<f4").tofile(out / "bias.f32")
    (out / "mask.u32").write_bytes(struct.pack("<I", word or 0))
    expected.tofile(out / "expected.f16")
    subprocess.run([replay, out, out / "actual.f16"], check=True)
    result = np.fromfile(out / "actual.f16", dtype="<f2").reshape(expected.shape)
    wrong = int(np.count_nonzero(expected.view("<u2") != result.view("<u2")))
    if wrong:
        raise RuntimeError(f"{name}: {wrong} mots différents")
    return {"case": name, "rows": list(rows), "compared": result.size, "different": wrong,
            "updated": int(np.count_nonzero(active)) * C,
            "weight_pack_sha256": hashlib.sha256(packed.tobytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "model", "rgb", "capture_weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--stem", action="store_true")
    parser.add_argument("--from-stem", type=Path, help="Fixture réelle du stem rejoué en C++/Slang")
    p = parser.parse_args()
    if p.stem and p.from_stem:
        parser.error("--stem et --from-stem ne s'appliquent pas au même nœud")
    rng = np.random.default_rng(23)
    input_shape = (3, 2 * HEIGHT, 2 * WIDTH) if p.stem else (HEIGHT, WIDTH, C)
    weight_shape = (C, 12 if p.stem else C, 3, 3)
    dyadic_input = (rng.integers(-6, 8, size=input_shape) / 16).astype("<f2")
    dyadic_weight = (rng.integers(-2, 3, size=weight_shape) / 64).astype("<f2")
    dyadic_bias = (rng.integers(-5, 6, size=C) / 32).astype("<f4")
    if sha(p.model) != SOURCE_SHA or sha(p.rgb) != RGB_SHA:
        raise ValueError("Le modèle ou l'image de la capture SPAN ne correspond pas")
    m = onnx.load(p.model)
    nodes = {n.name: n for n in m.graph.node}
    conv = nodes["/conv_1/conv_1.1/eval_conv/Conv" if p.stem else NODE]
    if p.stem:
        x, y = 436, 308
        rgb = np.memmap(p.rgb, dtype="<f4", mode="r", shape=(1080, 1920, 3))
        source = np.ascontiguousarray(rgb[y:y + HEIGHT * 2, x:x + WIDTH * 2].transpose(2, 0, 1), dtype="<f2")
        crop = [x, y, WIDTH * 2, HEIGHT * 2]
        capture_suffix = "stem_None"
    else:
        values, _, _, evidence = actual(p.model, p.rgb, WIDTH, HEIGHT)
        if conv.input[0] != evidence["taps"]["stem"] or list(nodes["/block_1/act1/Relu"].input) != list(conv.output):
            raise ValueError("Le point de coupe n'est plus S0 → C1/ReLU → T1")
        source, crop = values["stem"], evidence["crop_xywh"]
        capture_suffix = "c1_1"
    init = {value.name: numpy_helper.to_array(value) for value in m.graph.initializer}
    raw_weight, bias = (init[n] for n in conv.input[1:])
    if raw_weight.shape != weight_shape or bias.shape != (C,):
        raise ValueError("Géométrie des poids inattendue")
    captured_w = np.fromfile(p.capture_weights / f"W_{capture_suffix}.raw", dtype="<f4").reshape(raw_weight.shape)
    captured_b = np.fromfile(p.capture_weights / f"B_{capture_suffix}.raw", dtype="<f4")
    if not np.array_equal(captured_w, raw_weight) or not np.array_equal(captured_b, bias):
        raise ValueError("Les poids de la capture CUDA et de l'ONNX divergent")
    cases = [
        fixture(p.folder, "dyadic", p.replay, dyadic_input, dyadic_weight, dyadic_bias, (0, HEIGHT), None, p.stem),
        fixture(p.folder, "real", p.replay, source, raw_weight, bias, (0, HEIGHT), None, p.stem),
        fixture(p.folder, "real-masked-band", p.replay, source, raw_weight, bias, (3, 12), 0b1001, p.stem),
    ]
    if p.from_stem:
        expected_stem = np.fromfile(p.from_stem / "expected.f16", dtype="<f2").reshape(HEIGHT, WIDTH, C)
        produced_stem = np.fromfile(p.from_stem / "actual.f16", dtype="<f2").reshape(HEIGHT, WIDTH, C)
        if not np.array_equal(expected_stem.view("<u2"), produced_stem.view("<u2")):
            raise ValueError("Le premier nœud de la chaîne diffère de son oracle")
        cases.append(fixture(p.folder, "real-from-native-stem", p.replay, produced_stem,
                             raw_weight, bias, (0, HEIGHT), None))
    result = {
        "capture": 3, "node": 25 if p.stem else 26, "capture_rows": [128, 256] if p.stem else [126, 254],
        "weight_raw_match": True, "model_sha256": SOURCE_SHA, "input_sha256": RGB_SHA, "crop_xywh": crop,
        "source": "image de capture convertie NCHW FP16" if p.stem else "ORT CPU FP32 S0 converti en HWC FP16",
        "cases": cases,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
