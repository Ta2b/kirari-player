"""Vérification stricte des huit types présents, NCNN 20261020 ModelWriter."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

CONV = {"Convolution", "ConvolutionDepthWise", "Deconvolution"}
NO_DATA = {"Input", "Split", "ReLU", "BinaryOp", "TanH"}


def read_param(path):
    magic, header, *rows = path.read_text().splitlines()
    if magic != "7767517" or int(header.split()[0]) != len(rows):
        raise ValueError("header .param incorrect")
    parsed = []
    for row in rows:
        fields = row.split()
        kind, name = fields[:2]
        nb, nt = map(int, fields[2:4])
        boundary = 4 + nb + nt
        triples = tuple(fields[:boundary])
        attrs = dict(field.split("=", 1) for field in fields[boundary:])
        parsed.append((kind, name, triples, attrs))
    return header, parsed


class Weights:
    def __init__(self, path):
        self.path = path
        self.data = path.read_bytes()
        self.offset = 0

    def read(self, size):
        end = self.offset + size
        if end > len(self.data):
            raise ValueError(f"troncature poids: {self.path}")
        result = self.data[self.offset:end]
        self.offset = end
        return result

    def align4(self):
        if any(self.read((-self.offset) % 4)):
            raise ValueError("padding NCNN non nul")

    def tagged(self, count, half):
        tag, = struct.unpack("<I", self.read(4))
        if tag != (0x01306B47 if half else 0):
            raise ValueError(f"tag inattendu 0x{tag:08x}")
        buf = self.read(count * (2 if half else 4))
        self.align4()
        values = np.frombuffer(buf, dtype="<f2" if half else "<f4").astype("<f4", copy=False)
        if not np.isfinite(values).all():
            raise ValueError("constantes non finies")
        return values

    def raw_f32(self, count):
        result = self.read(4 * count)
        self.align4()
        return result


def verify(original_param, original_bin, flag0_param, flag0_bin, flag1_param, flag1_bin):
    original_header, original_layers = read_param(original_param)
    header, layers = read_param(flag0_param)
    if flag0_param.read_bytes() != flag1_param.read_bytes():
        raise ValueError("différence de param entre flags 0/1")
    if original_header != header or [x[2] for x in original_layers] != [x[2] for x in layers]:
        raise ValueError("topologie changée par ncnnoptimize")
    if original_bin.read_bytes() != flag0_bin.read_bytes():
        raise ValueError("le témoin flag0 n'est pas byte-identique")
    f32, f16 = Weights(flag0_bin), Weights(flag1_bin)
    counts = Counter()
    for kind, name, _, attrs in layers:
        if kind in CONV:
            count = int(attrs["6"])
            if count <= 0 or int(attrs.get("8", "0")) != 0:
                raise ValueError("poids quantifiés/vides hors contrat")
            if not np.array_equal(f32.tagged(count, False).view("<u4"),
                                  f16.tagged(count, True).view("<u4")):
                raise ValueError(f"{name}: différence de poids à valeur égale")
            counts["half_weight_values_exact"] += count
            counts["half_weight_tensors"] += 1
            if int(attrs.get("5", "0")):
                count = int(attrs["0"])
                if f32.raw_f32(count) != f16.raw_f32(count):
                    raise ValueError(f"{name}: biais modifié")
                counts["fp32_bias_values_byte_equal"] += count
        elif kind == "MemoryData":
            count = int(np.prod([int(attrs.get(k, "1")) for k in ("0", "1", "11", "2")]))
            if count <= 0:
                raise ValueError("MemoryData vide")
            if f32.raw_f32(count) != f16.raw_f32(count):
                raise ValueError(f"{name}: MemoryData modifié")
            counts["fp32_memorydata_values_byte_equal"] += count
        elif kind not in NO_DATA:
            raise ValueError(f"opération hors sous-ensemble : {kind}")
    if f32.offset != len(f32.data) or f16.offset != len(f16.data):
        raise ValueError("poids restants non expliqués")
    return dict(counts) | {
        "status": "exact_storage_conversion", "topology_equal": True,
        "optimize_flag0_weights_byte_identical": True, "flag0_flag1_param_byte_identical": True,
        "layers": len(layers), "f32_bytes": len(f32.data), "f16_bytes": len(f16.data),
        "f32_sha256": hashlib.sha256(f32.data).hexdigest(),
        "f16_sha256": hashlib.sha256(f16.data).hexdigest(),
        "param_sha256": hashlib.sha256(flag1_param.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts", type=Path)
    p.add_argument("stem", choices=["tfix", "span", "rife"])
    args = p.parse_args()
    base = args.artifacts / args.stem
    opt = args.artifacts / "optimize_f16_trial" / args.stem
    print(json.dumps(verify(Path(f"{base}.ncnn.param"), Path(f"{base}.ncnn.bin"),
                            Path(f"{opt}.flag0.param"), Path(f"{opt}.flag0.bin"),
                            Path(f"{opt}.flag1.param"), Path(f"{opt}.flag1.bin")), indent=2))
