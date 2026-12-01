#!/usr/bin/env python3
"""Isole le corps B4 FP32 du paquet NCNN déjà qualifié."""

import argparse
import hashlib
import json
from pathlib import Path
import struct


MODEL_SHA = "50b6112231c6142e985d45a6813efa3600c8018bad7ede0fb7186fa67ecc6810"
PARAM_SHA = "160746bdfef2ae0070fa0ab3562de893b322d34f209a1d012978debc8ed744f3"
WEIGHTS_SHA = "5d2b1286facf532d1bdbdc7d1ad15fbf94ab8352fd571858ababf45eb99110af"
ONNX_TAIL_NAME = "/block4/lastconv/lastconv.0/ConvTranspose"
BODY_TOP = "58"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def extract(package, output):
    param_file = package / "model.param"
    bin_file = package / "model.bin"
    audit = json.loads((package / "manifest.json").read_text())["audit"]
    model = Path(audit["source"])
    require(sha(param_file) == audit["param_sha256"] == PARAM_SHA
            and sha(bin_file) == audit["weights_sha256"] == WEIGHTS_SHA
            and sha(model) == audit["sha256"] == MODEL_SHA
            and audit["mode"] == "lift-fp32", "Paquet B4 différent de la référence GPU")
    magic, counts, *layers = param_file.read_text().splitlines()
    require(magic == "7767517" and counts == "52 60" and len(layers) == 52,
            "Compteurs NCNN différents de B4")
    op, name, ni, no, bottom, top, *params = layers[-1].split()
    require((op, name, ni, no, bottom, top) == ("Deconvolution", "deconv_20", "1", "1", BODY_TOP, "out0"),
            "Dernière couche B4 inattendue")
    d = {int(key): int(value) for key, value in (pair.split("=") for pair in params)}
    require(d == {0: 52, 1: 4, 2: 1, 3: 2, 4: 1, 5: 1, 6: 26624, 11: 4, 12: 1,
                  13: 2, 14: 1, 18: 0, 19: 0}, "Paramètres de la transposée différents")
    raw = bin_file.read_bytes()
    removed_bytes = 4 * (1 + d[0] + d[6])
    require(len(raw) > removed_bytes and struct.unpack_from("<I", raw, len(raw) - removed_bytes)[0] == 0,
            "La transposée ne termine pas le flux de poids FP32")
    require(layers[-2].split()[:6] == ["ReLU", "leakyrelu_9", "1", "1", "57", BODY_TOP],
            "La frontière ne désigne plus la dernière activation résiduelle")

    output.mkdir()
    path_param = output / "model.param"
    path_bin = output / "model.bin"
    path_param.write_text("\n".join((magic, "51 59", *layers[:-1])) + "\n")
    path_bin.write_bytes(raw[:-removed_bytes])
    descriptor = {
        "schema": 1,
        "parent_param_sha256": PARAM_SHA, "parent_bin_sha256": WEIGHTS_SHA,
        "onnx_source": str(model), "onnx_sha256": MODEL_SHA,
        "ncnn_input": {"name": "in0", "shape_nchw": [1, 28, 1088, 1920], "type": "f32"},
        "ncnn_output": {"name": BODY_TOP, "shape_nchw": [1, 32, 272, 480], "type": "f32"},
        "onnx_cut_before": ONNX_TAIL_NAME,
        "tail_head_activation": {"layout": "HWC32", "shape_hwc": [272, 480, 32], "type": "f16", "rounding": "RTE"},
        "matched_gpu": None, "param_sha256": sha(path_param), "weights_sha256": sha(path_bin),
        "retained_weight_bytes": len(raw) - removed_bytes,
        "removed_weight_bytes": removed_bytes,
        "removed_weights_sha256": hashlib.sha256(raw[-removed_bytes:]).hexdigest(),
    }
    (output / "body.json").write_text(json.dumps(descriptor, indent=2) + "\n")
    print(f"Corps NCNN B4 · 51 couches, sortie {BODY_TOP} FP32 · {descriptor['retained_weight_bytes']} octets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.package, args.output)
