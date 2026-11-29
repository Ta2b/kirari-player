#!/usr/bin/env python3
"""Mesure le réemploi des trois encodages de DistilDRBA lorsque seul l’instant change."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from couche_span import cuda_environment, digest, records
from plans_cudnn import convolution_plans
from serie import essai_exclusif


def split_manifest(source):
    raw = source.read_bytes()
    if raw[:8] != b"KZMLIR01":
        raise ValueError("manifeste du frontal SDK attendu")
    size = int.from_bytes(raw[8:16], "little")
    graph = json.loads(raw[16:16 + size])
    blob = raw[16 + size:]
    inputs = graph["inputs"]
    tensors = graph["tensors"]
    pair = tensors[inputs[0]]["dims"]
    if (graph["family"] != "motion" or graph["io"] != "f16" or len(inputs) != 2 or
            pair[:2] != [1, 7] or tensors[inputs[1]]["dims"] != pair or len(graph["outputs"]) != 1):
        raise ValueError("deux entrées Distil FP16 à sept plans sont requises")
    [encoder] = [op for op in graph["nodes"] if op["op"] == "KirariEncoder" and op["name"].endswith("/lot")]
    [features] = encoder["outs"]
    enc_shape = tensors[features]["dims"]
    if enc_shape != [3, 16, pair[2] // 4, pair[3] // 4] or tensors[features]["dtype"] != "f16":
        raise ValueError("la forme des trois encodages est inattendue")
    nodes = []
    needed = {features}
    for node in reversed(graph["nodes"]):
        if needed.intersection(node["outs"]):
            nodes.append(node)
            needed.difference_update(node["outs"])
            needed.update(node["ins"])
    if any(v != 0xffffffff and v not in inputs and "offset" not in tensors[v] for v in needed):
        raise ValueError("l'encodeur dépend d'une activation hors du sous-graphe")
    # Les primitives Slice importent un fragment MLIR. Auditer le code réellement tracé ensuite.
    direct = {**graph, "inputs": inputs + [len(tensors)], "tensors": tensors + [tensors[features]]}
    cache = {**graph, "outputs": [features], "nodes": nodes[::-1]}
    reuse = {**graph, "inputs": inputs + [features], "nodes": [n for n in graph["nodes"] if n is not encoder]}
    return {"direct": direct, "encodage": cache, "reprise": reuse}, blob, pair, enc_shape


def run(args):
    variants, blob, shape, enc_shape = split_manifest(args.manifeste)
    out = args.sortie
    out.mkdir(parents=True, exist_ok=False)
    for name, graph in variants.items():
        descriptor = json.dumps(graph, separators=(",", ":")).encode()
        model = out / (name + ".kzir")
        model.write_bytes(b"KZMLIR01" + len(descriptor).to_bytes(8, "little") + descriptor + blob)
        subprocess.run([args.frontal, model, out / (name + ".mlir")], check=True)

    source = (out / "encodage.mlir").read_text()
    h, w = shape[-2:]
    uses = []
    for line in source.splitlines():
        if "func.func @main(" in line:
            continue
        if re.search(r"%arg[01]\b", line):
            m = re.search(r"= stablehlo\.slice %arg([01]) \[0:1, ([03]:[36]), 0:(\d+), 0:(\d+)\]", line)
            if not m or (int(m[3]), int(m[4])) != (h, w):
                raise ValueError("l’encodeur consulte une donnée hors des trois images RVB")
            uses.append((m[1], m[2]))
    if sorted(uses) != [("0", "0:3"), ("0", "3:6"), ("1", "3:6")] or "stablehlo.custom_call" in source:
        raise ValueError("les trois tranches RVB de l’encodeur n’ont pas été reconnues")
    if any("stablehlo.custom_call" in (out / (v + ".mlir")).read_text() for v in ("direct", "reprise")):
        raise ValueError("appel externe présent dans les modèles du banc")

    inputs = []
    for i, original in enumerate(args.paires):
        if original.stat().st_size != np.prod(shape) * 2:
            raise ValueError(f"{original} : taille de paire incorrecte")
        filename = f"paire{i}.fp16"
        if args.instant is None:
            (out / filename).symlink_to(original.resolve())
        else:
            data = np.fromfile(original, dtype="<f2").reshape(shape)
            data[:, 6] = args.instant
            data.tofile(out / filename)
        inputs.append({"shape": shape, "file": filename})
    case = {"variants": ["direct", "reprise"], "resident_program": "encodage.mlir",
            "output": [1, 3, h, w], "inputs": inputs + [{"shape": enc_shape}]}
    (out / "case.json").write_text(json.dumps(case))
    with (out / "mesures.tsv").open("w") as stream:
        subprocess.run([args.banc, "measure-fragment", args.plugin, out, str(args.passes), str(args.chauffe)],
                       stdout=stream, stderr=subprocess.STDOUT, env=cuda_environment(args.plugin), check=True)
    stats = (out / "mesures.tsv").read_text()
    report = {"rounds": [], "memory_bytes": {}, "instant": args.instant, "manifest_sha256": digest(args.manifeste),
              "inputs_sha256": [digest(out / item["file"]) for item in inputs]}
    records(args, stats, report, case["variants"])
    elapsed = [int(line.split("\t")[2]) / 1e6 for line in stats.splitlines() if line.startswith("resident_input_ns\t")]
    if len(elapsed) != args.passes:
        raise ValueError("mesure de création des encodages incomplète")
    report["encodage_ms"] = {"median": float(np.median(elapsed)), "p95": float(np.percentile(elapsed, 95))}
    programs = [next(out.glob(v + ".mlir.*.pjrt")) for v in case["variants"]]
    all_plans, cached_plans, encoder_plans = [Counter(convolution_plans(f).values()) for f in [*programs, out / "encodage.mlir.pjrt"]]
    report["plans_cudnn"] = {"direct": all_plans.total(), "reprise": cached_plans.total(), "encodeur": encoder_plans.total(),
                             "plans_communs_avec_multiplicité": (all_plans & (cached_plans + encoder_plans)).total()}
    x, y = [np.fromfile(out / (v + ".fp16"), dtype="<f2") for v in case["variants"]]
    if x.size != 3*h*w or x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("sortie RVB FP16 invalide")
    delta = x.astype("f8") - y
    report["pixels"] = {"valeurs": int(x.size), "mots_distincts": int(np.count_nonzero(x.view("u2") != y.view("u2"))),
                        "max_abs": float(np.abs(delta).max()), "rms": float(np.sqrt(np.mean(delta**2)))}
    result = json.dumps(report, ensure_ascii=False, indent=2)
    (out / "rapport.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifeste", "frontal", "banc", "plugin", "sortie"):
        parser.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--paires", type=Path, nargs=2, required=True)
    parser.add_argument("--instant", type=float, help="u du graphe, avec les mêmes trois images")
    parser.add_argument("--passes", type=int, default=80)
    parser.add_argument("--chauffe", type=int, default=10)
    args = parser.parse_args()
    if args.passes < 1 or args.chauffe < 0 or (args.instant is not None and not 0 < args.instant < 1):
        parser.error("nombre de passes, chauffe ou instant invalide")
    with essai_exclusif():
        run(args)
