#!/usr/bin/env python3
"""Vérifie le paquet SPAN Balanced et produit l'oracle des deux images Nia sur CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[2]
ROOT = HERE.parents[4]
QUALIFIED = REPORT / "kirari-bake/span-capture-bridge-v1-4070ti.json"
PAIR_SHA = "31d9093da3c9696c53942f65540cea85e937ea83070bba6bb087874a48607cc7"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def package(path):
    qualified = json.loads(QUALIFIED.read_text())
    target = qualified["target"]
    if sha(path / "manifest.json") != target["package_manifest_sha256"]:
        raise ValueError("manifeste différent du SPAN Balanced qualifié")
    for file, digest in target["files"].items():
        if sha(path / file) != digest:
            raise ValueError(f"fichier SPAN différent de la qualification : {file}")
    manifest = json.loads((path / "manifest.json").read_text())
    model = Path(manifest["audit"]["source"])
    if sha(model) != qualified["model_sha256"]:
        raise ValueError("ONNX différent du SPAN Balanced qualifié")
    return model, qualified["model_sha256"]


def oracle(model, pair, out, threads):
    import onnx
    import onnxruntime as ort
    sys.path.insert(0, str(ROOT / "tools/bench/qualite"))
    from fp32 import promote

    if sha(pair) != PAIR_SHA or pair.stat().st_size != 11 * 1920 * 1088 * 2:
        raise ValueError("paire Nia différente")
    data = np.memmap(pair, dtype="<f2", mode="r", shape=(11, 1088, 1920))
    out.mkdir(parents=True, exist_ok=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(promote(onnx.load(model)).SerializeToString(), options,
                                   providers=["CPUExecutionProvider"])
    if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
        raise ValueError("interface SPAN ONNX différente")
    receipt = {"scope": "SPAN Balanced promu en FP32, ONNX Runtime CPU, pixels Nia du cadrage actif",
               "pair_sha256": PAIR_SHA, "model_sha256": sha(model), "ort": ort.__version__, "endpoints": {}}
    for name, first in (("a", 0), ("b", 3)):
        rgb = np.ascontiguousarray(data[None, first:first+3, 4:1084].astype(np.float32))
        output, = session.run(None, {session.get_inputs()[0].name: rgb})
        if output.shape != (1, 3, 2160, 3840) or not np.isfinite(output).all():
            raise ValueError("sortie SPAN ONNX invalide")
        raw = out / f"span-{name}.f16"
        output.astype("<f2").tofile(raw)
        receipt["endpoints"][name] = {"input_f32_sha256_raw_le": hashlib.sha256(rgb).hexdigest(),
                                      "output_f16_sha256": sha(raw), "min": float(output.min()),
                                      "max": float(output.max())}
    (out / "oracle.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--pair", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if (args.pair is None) != (args.out is None):
        parser.error("--pair et --out doivent être utilisés ensemble")
    model, digest = package(args.package)
    print(json.dumps({"span_balanced": str(model), "model_sha256": digest}), flush=True)
    if args.pair:
        oracle(model, args.pair, args.out, args.threads)
