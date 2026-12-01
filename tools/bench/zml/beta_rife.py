#!/usr/bin/env python3
"""Vérifie hors inférence le repli du bêta de chaque ResConv dans le HLO d'un exécutable PJRT."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import onnx

from permutation_rife import read_manifest
from pjrt_hlo import extract, fields, varint


def integers(data):
    offset = 0
    while offset < len(data):
        value, offset = varint(data, offset)
        yield value


def literal(inst):
    if inst[2] != b"constant":
        raise ValueError("un opérande de convolution attendu constant dépend du réseau")
    lit = dict(fields(inst[8]))
    shape = dict(fields(lit[1]))
    if shape[2] != 10:  # xla::PrimitiveType::F16
        raise ValueError("constante FP16 attendue")
    dims = list(integers(shape[3]))
    layout = dict(fields(shape[5]))
    major = list(reversed(list(integers(layout[1]))))
    if sorted(major) != list(range(len(dims))) or 6 in layout:  # layout tuilé
        raise ValueError("layout dense sans tuilage attendu")
    words = np.frombuffer(lit[11], dtype="<u2").reshape([dims[axis] for axis in major])
    return words.transpose(np.argsort(major))


def expected(model, identity=False):
    stages = {"rife_v4.22_lite.onnx": 4, "rife_v4.25.onnx": 5}.get(model.name)
    if not stages:
        raise ValueError("modèle attendu : rife_v4.22_lite.onnx ou rife_v4.25.onnx")
    net = onnx.load(model).graph
    weights = {t.name: onnx.numpy_helper.to_array(t) for t in net.initializer}
    betas = [name for name in weights if re.fullmatch(r"block\d+\.convblock\.\d+\.beta", name)]
    wanted = {f"block{s}.convblock.{r}.beta" for s in range(stages) for r in range(8)}
    if set(betas) != wanted:
        raise ValueError("nombre ou numérotation des ResConv inattendu")
    by_words = {}
    for name in betas:
        layer = name.removesuffix(".beta")
        beta, w, b = (weights[k] for k in (name, layer + ".conv.weight", layer + ".conv.bias"))
        if any(t.dtype != np.float16 for t in (beta, w, b)) or beta.shape != (1, w.shape[0], 1, 1):
            raise ValueError(f"{layer} : poids, biais ou facteur inattendus")
        scale = beta.reshape(-1).astype("f4")
        scaled_w = (w.astype("f4") * scale[:, None, None, None]).astype("<f2")
        if identity:
            if w.shape != (len(scale), len(scale), 3, 3):
                raise ValueError(f"{layer} : une identité centrée exige un filtre OI33 carré")
            diag = np.arange(len(scale))
            scaled_w[diag, diag, 1, 1] = scaled_w[diag, diag, 1, 1].astype("f4") + 1
        scaled_b = (b.astype("f4") * scale).astype("<f2")
        key = (w.shape, scaled_w.tobytes(), scaled_b.tobytes())
        if key in by_words:
            raise ValueError(f"poids indiscernables pour {layer} et {by_words[key]}")
        by_words[key] = layer
    return by_words


def compare_manifests(source, candidate, stages):
    before, after = (read_manifest(p) for p in (source, candidate))
    for key in ("io", "inputs", "outputs", "family", "tensors"):
        if before[key] != after[key]:
            raise ValueError(f"les manifestes diffèrent pour {key}")
    groups = []
    for old, new in zip(before["nodes"], after["nodes"], strict=True):
        expected = dict(old)
        if old["op"] == "KirariIFBlock":
            if old["i"] != [255, 1] or len(old["ins"]) != 31 or len(old["layers"]) != 11:
                raise ValueError(f"{old['name']} : bloc témoin ou phases du lecteur inattendus")
            # Les cinq premières entrées, les huit paires et la tête gardent leurs identifiants.
            expected["ins"] = [v for i, v in enumerate(old["ins"]) if i not in range(7, 29, 3)]
            expected["i"] = [0, 1, 2]
            groups.append(old["name"])
        if expected != new:
            raise ValueError(f"{old['name']} : divergence de topologie ou de recette dans le manifeste SDK")
    encoders = [n for n in before["nodes"] if n["op"] == "KirariEncoder"]
    resizes = [n for n in before["nodes"] if n["op"] == "Resize"]
    if (len(groups) != stages or len(encoders) != 1 or encoders[0]["i"] != [1] or not resizes
            or any(bool(r.get("upsample_phases")) != (stages == 4) for r in resizes)):
        raise ValueError("groupes, encodeur ou phases de redimensionnement du lecteur inattendus")
    return {"blocs": groups, "encodeurs": len(encoders), "resize_par_phases": stages == 4}


def audit(model, executable, identity=False):
    wanted = expected(model, identity)
    total = len(wanted)
    hlo = executable.read_bytes() if executable.suffix == ".pb" else extract(executable)
    module = list(fields(hlo))
    payloads = [data for tag, data in module if tag == 22]
    matches = []
    for tag, computation in module:
        if tag != 3:
            continue
        ops = [dict(fields(inst)) for key, inst in fields(computation) if key == 2]
        ids = {op.get(35, 0): op for op in ops}
        for op in ops:
            if op.get(28) != b"__cudnn$convBiasActivationForward":
                continue
            args = list(integers(op.get(36, b"")))
            if identity:
                if len(args) != 3:
                    continue
            elif len(args) != 4 or args[0] != args[3]:
                continue
            if any(ids[i][2] != b"constant" for i in args[1:3]):
                continue
            conv = dict(fields(op[16]))
            # Les littéraux reprennent leur ordre logique, puis celui de l'ONNX : OIHW.
            axes = (conv.get(4, 0), conv.get(3, 0), *integers(conv[6]))
            w, b = literal(ids[args[1]]).transpose(axes), literal(ids[args[2]])
            layer = wanted.pop((w.shape, w.tobytes(), b.tobytes()), None)
            if not layer:
                continue
            config = op.get(43, b"")
            if ref := op.get(99):
                ref = dict(fields(ref))
                config = payloads[ref[2]] if 2 in ref else ref.get(1, b"")
            params = json.loads(bytes(config))["cudnn_conv_backend_config"]
            if params.get("side_input_scale", 0) != (0 if identity else 1) or params["conv_result_scale"] != 1:
                raise ValueError(f"{layer} : échelle de convolution ou d'entrée résiduelle inattendue")
            if params["activation_mode"] == "kLeakyRelu" and params["leakyrelu_alpha"] != float(np.float16(0.2)):
                raise ValueError(f"{layer} : pente de LeakyReLU inattendue")
            matches.append({"couche": layer, "instruction": bytes(op[1]).decode(),
                            "operandes": [bytes(ids[i][1]).decode() for i in args],
                            "activation": params["activation_mode"]})
    if wanted:
        raise ValueError("ResConv sans correspondance exacte : " + ", ".join(sorted(wanted.values())))
    return {"identite_dans_filtre": identity, "modele": model.name, "onnx_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "hlo_sha256": hashlib.sha256(hlo).hexdigest(), "couches": total,
            "activations_cudnn": dict(Counter(m["activation"] for m in matches)), "instructions": matches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modele", type=Path)
    parser.add_argument("executable", type=Path, help="fichier .pjrt ou HloModuleProto .pb extrait")
    parser.add_argument("--identite", action="store_true",
                        help="attendre les filtres FP16 avec identité et seulement trois opérandes cuDNN")
    parser.add_argument("--manifeste-temoin", type=Path, help="comparer aussi tous les nœuds au manifeste .mlir.kzir du lecteur témoin")
    args = parser.parse_args()
    if args.manifeste_temoin and (not args.identite or args.executable.suffix != ".pjrt"):
        parser.error("--manifeste-temoin demande --identite et le cache .pjrt du lecteur candidat")
    report = audit(args.modele, args.executable, args.identite)
    if args.manifeste_temoin:
        # Le lecteur nomme le cache <module>.mlir.<empreinte greffon>.<carte>.pjrt.
        module, delimiter, _ = args.executable.name.rpartition(".mlir.")
        if not delimiter:
            parser.error("le nom du cache ne contient pas le module .mlir du lecteur")
        candidate = args.executable.with_name(module + ".mlir.kzir")
        report["manifeste"] = compare_manifests(args.manifeste_temoin, candidate, report["couches"] // 8)
    print(json.dumps(report, indent=2, ensure_ascii=False))
