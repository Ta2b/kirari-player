#!/usr/bin/env python3
"""C1 Performance calibrée du paquet C48 sur une entrée RGB FP16 du lecteur."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tomllib
import zlib

import ml_dtypes
import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

import couche_span
import origine
import pjrt_hlo
from serie import essai_exclusif

C, H, W = 48, 540, 960
VARIANTS = ["qdq", "fp8"]
E4 = ml_dtypes.float8_e4m3fn


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def q8(x):
    return np.clip(x, -448, 448).astype(E4)


def activation_c1(model, node, capture):
    file = capture.parent / "Entree.rgb.f16"
    meta = json.loads(capture.read_text())["tampons"][file.name]
    if couche_span.digest(file) != meta["sha256"] or meta["forme_nchw"] != [1, 3, 1080, 1920]:
        raise ValueError("capture RGB du lecteur invalide")
    rgb = np.fromfile(file, "<f2").reshape(1, 3, 1080, 1920)
    key = model.graph.input[0].name
    shape = model.graph.input[0].type.tensor_type.shape.dim
    for d, n in zip(shape, rgb.shape, strict=True):
        d.dim_value = n
    cut = onnx.utils.Extractor(onnx.shape_inference.infer_shapes(model)).extract_model([key], [node.input[0]])
    x = session(cut).run(None, {key: rgb})[0]
    if x.shape != (1, C, H, W) or not np.isfinite(x).all():
        raise ValueError("activation C1 invalide")
    return x


def calibration(args, out):
    receipt = tomllib.loads(args.recu.read_text())
    for key, expected in {"precision": "fp8", "accumulator": "f32", "passed": True, "blocks": 5, "channels": C,
                          "source_sha256": couche_span.digest(args.onnx), "model_sha256": couche_span.digest(args.paquet)}.items():
        if receipt.get(key) != expected:
            raise ValueError(f"reçu incompatible, champ {key}")
    pack = args.paquet.read_bytes()
    magic, ver, blocks, padded, real, size, crc, flags = struct.unpack_from("<8sIIIIQII", pack)
    if (magic, ver, blocks, padded, real, flags) != (b"AJPSPAN8", 2, 5, 64, C, 0) or size != len(pack) - 40 or zlib.crc32(pack[40:]) != crc:
        raise ValueError("en-tête ou CRC du paquet Performance calibré incohérent")
    scales = np.frombuffer(pack, "<f4", count=16, offset=40)
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("échelle d'activation invalide")
    off = 40 + scales.nbytes + 64 * 3 * 3 * 16 * 2 + 64 * 4
    raw = np.frombuffer(pack, "<f2", count=64 * 3 * 3 * 64, offset=off)
    weight = raw.reshape(64, 3, 3, 64)[:C, :, :, :C].astype(np.float32)
    bias = np.frombuffer(pack, "<f4", count=C, offset=off + raw.nbytes)
    model = onnx.load(args.onnx)
    node = next(n for n in model.graph.node if n.name == "/block_1/c1_r/eval_conv/Conv")
    tensors = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer if t.name in node.input[1:]}
    np.testing.assert_array_equal(weight.transpose(0, 3, 1, 2), tensors[node.input[1]])
    np.testing.assert_array_equal(bias, tensors[node.input[2]])
    factors = np.max(np.abs(weight), axis=(1, 2, 3)) / np.float32(448)
    factors = np.where(factors > 0, factors, np.float32(1))
    codes = q8(weight / factors[:, None, None, None])
    alpha = factors * scales[0]
    dq = (codes.astype(np.float32) * factors[:, None, None, None]).astype("<f2")
    with (out / "c1.bin").open("xb") as file:
        for t in (scales[:1], alpha, bias, codes, dq):
            file.write(t.tobytes())
    x = activation_c1(model, node, args.capture)
    x.transpose(0, 2, 3, 1).astype("<f2").tofile(out / "activation.f16")
    return receipt, scales, codes, alpha, bias, x


def reference(x, scale, weight, alpha, bias):
    # Même grille E4M3 et mêmes 48 échelles que le mode CUDA du reçu.
    # L'ONNX CPU ne calcule que la convolution sur les codes E4M3 élargis.
    inp = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, C, H, W])
    ret = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, C, H, W])
    node = helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1])
    filt = numpy_helper.from_array(weight.astype(np.float32).transpose(0, 3, 1, 2).copy(), "w")
    model = helper.make_model(helper.make_graph([node], "c1_fp8_oracle", [inp], [ret], [filt]),
                              opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    q = q8(x.astype(np.float32) / scale).astype(np.float32)
    acc = session(model).run(None, {"x": q})[0]
    r1 = np.maximum(0, acc * alpha[None, :, None, None] + bias[None, :, None, None]).astype(np.float16)
    return r1.transpose(0, 2, 3, 1)


def diff(x, y, next_scale):
    delta = x.astype(np.float32) - y
    if not np.isfinite(delta).all():
        raise ValueError("sortie C1 non finie")
    rmse = float(np.sqrt(np.mean(np.square(delta, dtype=np.float64))))
    x8, y8 = (q8(t.astype(np.float32) / next_scale).view(np.uint8) for t in (x, y))
    return {
        "elements": x.size,
        "fp16_differents": int(np.count_nonzero(x.view(np.uint16) != y.view(np.uint16))),
        "rms": rmse, "maximum": float(np.max(np.abs(delta))),
        "codes_entree_c2_differents": int(np.count_nonzero(x8 != y8)),
    }


def convolution_types(cache):
    # ShapeProto.element_type et HloInstructionProto.operand_ids du greffon.
    def tensor(raw):
        shape = dict(pjrt_hlo.fields(raw))
        return {10: "f16", 11: "f32", 16: "bf16", 20: "f8e4m3fn"}.get(shape.get(2), str(shape.get(2)))

    result = []
    for key, comp in pjrt_hlo.fields(pjrt_hlo.extract(cache)):
        if key != 3:
            continue
        nodes = [dict(pjrt_hlo.fields(n)) for field, n in pjrt_hlo.fields(comp) if field == 2]
        by_id = {n.get(35, 0): n for n in nodes}
        for n in nodes:
            target = bytes(n.get(28, b"")).decode()
            if not target.startswith("__cudnn$conv"):
                continue
            data = n.get(36, b"")
            types = []
            offset = 0
            while offset < len(data):
                idx, offset = pjrt_hlo.varint(data, offset)
                types.append(tensor(by_id[idx][3]))
            result.append({"cible": target, "operandes": types})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("recu", "paquet", "onnx", "capture", "frontal", "banc", "plugin", "sortie"):
        parser.add_argument("--" + key, required=True, type=lambda s: Path(s).absolute())
    parser.add_argument("--passes", type=int, default=80)
    parser.add_argument("--chauffe", type=int, default=15)
    args = parser.parse_args()
    if args.passes < 2 or args.chauffe < 1:
        parser.error("deux passes et une chauffe au minimum")
    out = args.sortie
    out.mkdir(parents=True, exist_ok=False)
    with essai_exclusif():
        receipt, scales, codes, alpha, bias, x = calibration(args, out)
        oracle = reference(x, scales[0], codes, alpha, bias)
    shape = [1, H, W, C]
    case = {"variants": VARIANTS, "inputs": [{"shape": shape, "file": "activation.f16"}], "output": shape}
    (out / "case.json").write_text(json.dumps(case, indent=2))
    subprocess.run([args.frontal, out / "c1.bin", out], check=True)
    env = couche_span.cuda_environment(args.plugin)
    log_path = out / "pjrt.tsv"
    with essai_exclusif(), log_path.open("w") as log:
        subprocess.run(
            [args.banc, "measure-fragment", args.plugin, out, str(args.passes), str(args.chauffe)],
            env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    artifacts = (args.paquet, args.onnx, args.capture, args.plugin, args.frontal, args.banc, out / "activation.f16")
    report = {
        "receipt": receipt, "input_scale": float(scales[0]), "next_scale": float(scales[1]),
        "sha256": {str(path): couche_span.digest(path) for path in artifacts},
        "XLA_FLAGS": env["XLA_FLAGS"], "rounds": [], "memory_bytes": {}, "hlo": {}, "erreurs": {},
    }
    couche_span.records(args, log_path.read_text(errors="replace"), report, VARIANTS)
    y = {}
    for name in VARIANTS:
        [cache] = out.glob(f"{name}.mlir.*.0.pjrt")
        report["hlo"][name] = origine.audit(out / (name + ".mlir"), cache, out)
        report["hlo"][name]["types_conv"] = convolution_types(cache)
        y[name] = np.memmap(out / (name + ".fp16"), "<f2", mode="r", shape=tuple(shape))
        report["erreurs"][name + "_oracle_e4m3"] = diff(y[name], oracle, scales[1])
    report["erreurs"]["fp8_qdq"] = diff(y["fp8"], y["qdq"], scales[1])
    convs = report["hlo"]["fp8"]["types_conv"]
    report["convolution_cudnn_e4m3_verifiee"] = (
        len(convs) == 1
        and convs[0]["cible"] == "__cudnn$convForwardGraph"
        and convs[0]["operandes"][:2] == ["f8e4m3fn"] * 2
    )
    result = out / "rapport.json"
    result.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(result)
    if not report["convolution_cudnn_e4m3_verifiee"]:
        raise SystemExit("Pas de convolution cuDNN consommant deux opérandes E4M3 dans ce binaire")


if __name__ == "__main__":
    main()
