"""Oracle scalaire du to_pixel CUDA et des deux formats de surface du ring."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "span-native-conv"))
from check_c2 import require, t1_activations
from verify_cpu import RGB_SHA, SOURCE_SHA, affine_1x1, fixed_sum, sha, stored

W, H, CI, CO = 35, 13, 64, 48
NODE = "/to_pixel/eval_conv/Conv"


def cuda_pack(weight):
    """Le paquet s'écrit par registre de lane, indépendamment du décodage Slang."""
    bits = weight.transpose(2, 3, 1, 0).astype("<f2").view("<u2").reshape(9, CI, CO)
    words = []
    for tap in bits:
        for kc in range(4):
            for npair in range(3):
                for lane in range(32):
                    k = kc * 16 + (lane % 4) * 2
                    for column in range(2):
                        co = (2 * npair + column) * 8 + lane // 4
                        for ci in (k, k + 8):
                            words.append(int(tap[ci, co]) | (int(tap[ci + 1, co]) << 16))
    return np.array(words, dtype="<u4")


def oracle(stem, weight, bias):
    src = np.pad(stem.astype(np.float32), ((1, 1), (1, 1), (0, 0)))
    acc = np.zeros((H, W, CO), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            values = src[dy:dy + H, dx:dx + W]
            acc = affine_1x1(values, weight[:, :, dy, dx].T.astype(np.float32), acc)
    pixels = stored(fixed_sum(acc) + bias.astype(np.float32)).astype("<f2")
    return pixels.reshape(H, W, 3, 4, 4).transpose(2, 0, 3, 1, 4).reshape(3, 4 * H, 4 * W)


def uniform(x, y, salt):
    mask = (1 << 32) - 1
    v = (0x9E3779B1 * x ^ 0x85EBCA77 * y ^ salt * 0xC2B2AE3D) & mask
    v = (747796405 * v + 2891336453) & mask
    v = (((v >> ((v >> 28) + 4)) ^ v) * 277803737) & mask
    return ((v ^ (v >> 22)) >> 8).astype(np.float32) / np.float32(1 << 24)


def ring(planar, dimensions, dither):
    sw, sh = dimensions
    rgb = np.clip(planar[:, :sh, :sw].transpose(1, 2, 0).astype(np.float32), 0.0, 1.0)
    rgba = np.full((sh, sw, 4), 65535, dtype="<u2")
    rgba[..., :3] = (rgb * np.float32(65535) + np.float32(.5)).astype("<u2")
    q = rgb * np.float32(1023) + np.float32(.5)
    if dither:
        yy, xx = np.indices((sh, sw), dtype=np.uint64)
        q += ((uniform(xx, yy, 5) + uniform(xx, yy, 6)) - np.float32(1.0))[..., None]
    r, g, b = np.clip(q, np.float32(0), np.float32(1023)).astype("<u4").transpose(2, 0, 1)
    return rgba, r | (g << 10) | (b << 20) | (np.uint32(3) << 30)


def fixture(root, builds, name, stem, weight, bias, rows, dimensions, word=None, dither=False):
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = rows
    sw, sh = dimensions
    params = [W, H, lo, hi, word is not None, sw, sh, dither]
    (out / "params.bin").write_bytes(struct.pack("<8I", *params))
    (out / "mask.u32").write_bytes(struct.pack("<I", word or 0))
    stem.tofile(out / "stem.f16")
    cuda_pack(weight).tofile(out / "weights.u32")
    weight.transpose(0, 2, 3, 1).astype("<f2").tofile(out / "weight-cuda-source.f16")
    bias.astype("<f4").tofile(out / "bias.f32")
    full = oracle(stem, weight, bias)
    active_low = np.zeros((H, W), dtype=bool)
    active_low[lo:hi] = True
    if word is not None:
        yy, xx = np.indices(active_low.shape)
        tile = np.maximum(yy - lo, 0) // 8 * ((W + 31) // 32) + xx // 32
        active_low &= ((word >> tile) & 1) != 0
    active = active_low.repeat(4, axis=0).repeat(4, axis=1)
    rgba, rgb10 = ring(full, dimensions, dither)
    outputs = {}
    for sink, expected, region, seed_value, suffix in (
        ("planar", full.transpose(1, 2, 0), active, -946.0, "f16"),
        ("rgba16", rgba, active[:sh, :sw], 401, "u16"),
        ("rgb10a2", rgb10, active[:sh, :sw], 0x24567890, "u32"),
    ):
        seed = np.full_like(expected, seed_value)
        keep = seed.copy()
        keep[region] = expected[region]
        if sink == "planar":
            seed, keep = seed.transpose(2, 0, 1).copy(), keep.transpose(2, 0, 1).copy()
        seed.tofile(out / f"seed-{sink}.{suffix}")
        keep.tofile(out / f"expected-{sink}.{suffix}")
        actual_path = out / f"actual-{sink}.{suffix}"
        subprocess.run([builds / sink / "replay_cpu", out, actual_path], check=True)
        actual = np.fromfile(actual_path, dtype=keep.dtype)
        word_dtype = "<u2" if keep.dtype.itemsize == 2 else "<u4"
        wrong = int(np.count_nonzero(actual.view(word_dtype) != keep.ravel().view(word_dtype)))
        require(wrong == 0, f"{name}/{sink}: {wrong} mots différents")
        outputs[sink] = {"words": keep.size, "different": wrong, "sha256": sha(actual_path)}
    for sink, suffix in (("rgba16", "u16"), ("rgb10a2", "u32")):
        name_dual = "planar-" + sink
        actual_ring = out / f"actual-{name_dual}.{suffix}"
        actual_planar = out / f"actual-{name_dual}.f16"
        subprocess.run([builds / name_dual / "replay_cpu", out, actual_ring, actual_planar], check=True)
        require(sha(actual_ring) == outputs[sink]["sha256"] and sha(actual_planar) == outputs["planar"]["sha256"],
                f"Sortie simultanée différente : {name}/{sink}")
        outputs[name_dual] = {"words": outputs[sink]["words"] + outputs["planar"]["words"], "different": 0,
                              "planar_sha256": sha(actual_planar), "ring_sha256": sha(actual_ring)}
    if (builds / "replay_cuda").exists():
        check = subprocess.check_output([builds / "replay_cuda", out, "--verify-pack"], text=True).strip()
        require(check == "mots_poids_cuda_exacts=13824", "Paquet différent du CUDA archivé")
    return {"case": name, "params": params, "written_pixels": int(active.sum()),
            "written_surface_pixels": int(active[:sh, :sw].sum()), "outputs": outputs,
            "weight_pack_sha256": sha(out / "weights.u32")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("builds", "model", "capture_weights", "bridge", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--from-gate-cat", type=Path, help="Sortie S0 du témoin CPU réel gate_cat")
    p = parser.parse_args()
    rgb = p.capture_weights / "X.raw"
    require(sha(p.model) == SOURCE_SHA and sha(rgb) == RGB_SHA, "Modèle ou image authentique différent")
    bridge = json.loads(p.bridge.read_text())
    recipe = bridge["cuda"]
    tail = recipe["tail_outside_capture"]
    require(recipe["graph"] == 3 and tail["node"] == NODE and len(recipe["nodes"]) == 125
            and all(n["op"] != tail["op"] for n in recipe["nodes"])
            and recipe["nodes"][-1]["op"] == "c3_gate_cat" and recipe["nodes"][-1]["writes"] == ["S0"],
            "Le point de coupure CUDA S0 avant pixel a changé")
    model = onnx.load(p.model)
    nodes = {n.name: n for n in model.graph.node}
    conv = nodes[NODE]
    depth = nodes["/upsampler/DepthToSpace"]
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in depth.attribute}
    require(list(conv.output) == list(depth.input) and conv.input[0] == nodes["/conv_cat/Conv"].output[0]
            and attrs == {"blocksize": 4, "mode": b"CRD"}, "Frontière CRD différente")
    init = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    weights, bias = (init[n] for n in conv.input[1:])
    require(weights.shape == (CO, CI, 3, 3) and bias.shape == (CO,), "Géométrie pixel différente")
    require(hashlib.sha256(weights.tobytes()).hexdigest() == tail["weights_sha256"]
            and hashlib.sha256(bias.tobytes()).hexdigest() == tail["bias_sha256"], "Poids pixel de recette différents")
    wf, bf = p.capture_weights / "W_pixel_None.raw", p.capture_weights / "B_pixel_None.raw"
    require(np.array_equal(weights, np.fromfile(wf, dtype="<f4").reshape(weights.shape)) and
            np.array_equal(bias, np.fromfile(bf, dtype="<f4")), "Poids exportés de la capture différents")
    real, = t1_activations(model, [conv.input[0]], rgb)
    rng = np.random.default_rng(42)
    dyadic_input = (rng.integers(-4, 8, size=(H, W, CI)) / 16).astype("<f2")
    dyadic_weight = (rng.integers(-1, 2, size=(CO, CI, 3, 3)) / 64).astype("<f2")
    dyadic_bias = (rng.integers(-5, 6, size=CO) / 32).astype("<f4")
    cases = [
        fixture(p.out, p.builds, "dyadic", dyadic_input, dyadic_weight, dyadic_bias, (0, H), (4 * W, 4 * H)),
        fixture(p.out, p.builds, "real", real, weights, bias, (0, H), (4 * W, 4 * H)),
        fixture(p.out, p.builds, "real-cropped-masked-dithered", real, weights, bias,
                (3, 12), (137, 49), 0b1001, True),
    ]
    upstream = None
    if p.from_gate_cat:
        upstream = sha(p.from_gate_cat)
        require(upstream == "13f37fc296b7eeef050c23b9fcb1628ee229e084443a4bbf48cb55a4a76d0e12",
                "Sortie gate_cat différente de l'oracle archivé")
        stem = np.fromfile(p.from_gate_cat, dtype="<f2").reshape(H, W, CI)
        cases.append(fixture(p.out, p.builds, "real-from-gate-cat", stem, weights, bias,
                             (0, H), (4 * W, 4 * H)))
    print(json.dumps({"capture": 3, "tail_outside_capture": tail, "model_sha256": SOURCE_SHA, "rgb_sha256": RGB_SHA,
                      "crop_xywh": [436, 308, 2 * W, 2 * H], "source": "ORT CPU FP32 S0 après conv_cat → HWC FP16",
                      "weights_f32_sha256": sha(wf), "bias_f32_sha256": sha(bf),
                      "native_pack_verified": (p.builds / "replay_cuda").exists(), "gate_cat_upstream_sha256": upstream,
                      "shaders": {name: sha(p.builds / name / "pixel.spv") for name in ("planar", "rgba16", "rgb10a2", "planar-rgba16", "planar-rgb10a2")},
                      "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
