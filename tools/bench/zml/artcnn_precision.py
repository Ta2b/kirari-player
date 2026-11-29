"""Contrôle du corps FP16 des deux ArtCNN avec le frontal Zig du lecteur."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from types import SimpleNamespace

import numpy as np

from couche_span import cuda_environment, records
from serie import essai_exclusif


MANIFESTS = {
    "610d3fe8221a2a8a5343fab9d27b6fc5a6bf8b7c8a8081bb4a2f3124da1e32f5": 16,
    "388caa0fdd2333662fbfe26db8bca9ac0f7748682af2ccc7a49eed06f90eef12": 32,
}
SHAPE_IN = [1, 3, 1080, 1920]
SHAPE_OUT = [1, 3, 2160, 3840]
VARIANTS = ["stock", "mixte"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cast(spec, nodes, value, dtype, name):
    slot = len(spec["tensors"])
    spec["tensors"].append({"dims": spec["tensors"][value]["dims"], "dtype": dtype})
    nodes.append({"op": "Cast", "name": name, "ins": [value], "outs": [slot]})
    return slot


def convert_body(path, destination):
    """Conserver tous les octets de poids FP32 et demander leur conversion dans le graphe."""
    width = MANIFESTS[digest(path)]
    raw = path.read_bytes()
    size, = struct.unpack_from("<Q", raw, 8)
    spec = json.loads(raw[16:16 + size])
    blob = raw[16 + size:]
    tensors = spec["tensors"]
    old = spec["nodes"]
    nodes = deepcopy(old[:5])
    luma = old[1]["outs"][0]
    ids = {luma: cast(spec, nodes, luma, "f16", "ArtCNN_FP16/luminance")}
    weights = {}
    for node in deepcopy(old[5:17]):
        assert node["op"] in {"Conv", "Add", "Relu"} and len(node["outs"]) == 1
        if node["op"] == "Conv":
            for value in node["ins"][1:]:
                t = tensors[value]
                assert t["dtype"] == "f32" and value not in ids
                a = np.frombuffer(blob, "<f4", count=t["size"] // 4, offset=t["offset"])
                b = a.astype("<f2").astype("<f4")
                weights[str(value)] = {"count": a.size, "changed": int(np.count_nonzero(a != b)),
                                       "max_abs": float(np.max(np.abs(a - b)))}
                ids[value] = cast(spec, nodes, value, "f16", node["name"] + "/fp16")
        node["ins"] = [ids[v] for v in node["ins"]]
        out, = node["outs"]
        assert tensors[out]["dtype"] == "f32"
        ids[out] = len(tensors)
        tensors.append({"dims": tensors[out]["dims"], "dtype": "f16"})
        node["outs"] = [ids[out]]
        nodes.append(node)
    final = old[16]["outs"]
    assert old[17]["op"] == "DepthToSpace" and old[17]["ins"] == final
    nodes.append({"op": "Cast", "name": "ArtCNN_FP16/retour_fp32", "ins": [ids[final[0]]], "outs": final})
    spec["nodes"] = nodes + old[17:]
    msg = json.dumps(spec, separators=(",", ":"), ensure_ascii=False).encode()
    destination.write_bytes(raw[:8] + struct.pack("<Q", len(msg)) + msg + blob)
    return {"canaux": width, "poids_et_biais": weights, "blob_fp32_sha256": hashlib.sha256(blob).hexdigest()}


def compare(directory):
    arrays = [np.memmap(directory / (v + ".fp16"), dtype="<f2", mode="r", shape=SHAPE_OUT) for v in VARIANTS]
    total, squares, peak = 0, 0.0, 0.0
    for start in range(0, SHAPE_OUT[2], 32):
        x, y = [a[:, :, start:start + 32].astype("f4") for a in arrays]
        delta = np.abs(x - y)
        if not np.isfinite(delta).all():
            raise ValueError("sortie non finie")
        total += int(np.count_nonzero(x != y))
        peak = max(peak, float(delta.max()))
        squares += np.sum(delta * delta, dtype="f8")
    mse = squares / np.prod(SHAPE_OUT)
    return {"max_abs": peak, "rmse": float(np.sqrt(mse)),
            "psnr_db": float(-10 * np.log10(mse)) if mse else None,
            "valeurs_differentes": total, "valeurs": int(np.prod(SHAPE_OUT))}


def logged(command, filename, env):
    with filename.open("w") as stream:
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def check_convolutions(path, body_type):
    source = path.read_text()
    convs = [line.split(" : (")[-1].split(" loc(")[0] for line in source.splitlines()
             if " = stablehlo.convolution(" in line]
    if len(convs) != 8 or "1x3x1x1xf32>" not in convs[0] or convs[0].count("xf32>") != 3:
        raise ValueError(f"{path} : convolution RVB vers luminance FP32 attendue")
    if not all(conv.count(f"x{body_type}>") == 3 for conv in convs[1:]):
        raise ValueError(f"{path} : types des sept convolutions du corps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "frontend", "runner", "plugin", "fixture", "output"):
        parser.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--runs", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    dest = args.output
    env = cuda_environment(args.plugin)
    report = convert_body(args.manifest, dest / "mixte.kzir")
    report.update(manifest=digest(args.manifest), frontend=digest(args.frontend), pjrt=digest(args.plugin),
                  rounds=[], memory_bytes={}, samples={})
    original = args.manifest.with_suffix("")
    with essai_exclusif():
        for variant, manifest in zip(VARIANTS, (args.manifest, dest / "mixte.kzir"), strict=True):
            logged([args.frontend, manifest, dest / (variant + ".mlir")], dest / (variant + ".log"), env)
            check_convolutions(dest / (variant + ".mlir"), "f16" if variant == "mixte" else "f32")
        frames = json.loads((args.fixture / "capture.json").read_text())["frames"]
        measured = [frames[-1], next(f for f in frames if f["sha256"] != frames[-1]["sha256"])]
        for index, frame in enumerate(measured):
            image = args.fixture / frame["fichier"]
            if digest(image) != frame["sha256"]:
                raise ValueError("empreinte de l’entrée de lecture")
            alias = "frame-" + frame["id"] + ".f16"
            (dest / alias).symlink_to(image)
            (dest / "case.json").write_text(json.dumps({
                "variants": VARIANTS, "inputs": [{"file": alias, "shape": SHAPE_IN}], "output": SHAPE_OUT,
                "reuse_executables": index != 0,
            }))
            log = dest / ("frame-" + frame["id"] + ".log")
            logged([args.runner, "measure-fragment", args.plugin, dest, str(args.runs if index == 0 else 2),
                    str(args.warmup if index == 0 else 1)], log, env)
            if index == 0:
                records(SimpleNamespace(passes=args.runs), log.read_text(), report, VARIANTS)
            report["samples"][frame["fichier"]] = {"pts_us": int(frame["pts_us"]), **compare(dest)}
    report["stock_mlir"] = digest(dest / "stock.mlir")
    report["stock_mlir_lecture_archive"] = digest(original)
    (dest / "rapport.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
