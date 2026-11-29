#!/usr/bin/env python3
"""Mesure le choix du côté DistilDRBA déjà connu du lecteur pour un instant FP16."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

import numpy as np

from couche_span import cuda_environment, digest, records
from plans_cudnn import convolution_plans
from serie import essai_exclusif


def specialisation(graph, blob, instant):
    nodes = {n["name"]: n for n in graph["nodes"]}
    tensors = graph["tensors"]

    def matched(name, op, args):
        node = nodes[name]
        if node["op"] != op or len(node["outs"]) != 1 or len(node["ins"]) != len(args):
            raise ValueError(f"{name} : opération différente du DistilDRBA attendu")
        for actual, expected in zip(node["ins"], args):
            if isinstance(expected, str):
                if nodes[expected]["outs"] != [actual]:
                    raise ValueError(f"{name} : raccord du coefficient différent")
            elif expected is not None:
                t = tensors[actual]
                if (t["dtype"] != "f16" or t["dims"] or t["size"] != 2 or
                        np.frombuffer(blob, "<f2", count=1, offset=t["offset"])[0] != expected):
                    raise ValueError(f"{name} : coefficient différent")
        return node

    shape = [1, 7, 768, 1280]
    if (graph["io"] != "f16" or len(graph["inputs"]) != 2 or
            any(tensors[i]["dims"] != shape for i in graph["inputs"])):
        raise ValueError("deux paires de lecture FP16 en 1280×768 sont requises")
    matched("/Mul", "Mul", ["/Slice_5", 2])
    matched("/Sub", "Sub", [1, "/Mul"])
    matched("/Mul_1", "Mul", ["/Sub", 4096])
    matched("/Clip", "Clip", ["/Mul_1", 0, 1])
    matched("/Sub_1", "Sub", [1, "/Clip"])
    # Le temps de chaque pixel est identique dans les deux paires du banc.
    u = np.float16(instant)
    values = np.arange(0x3c01, dtype="<u2").view("<f2")
    with np.errstate(over="ignore"):
        sides = np.clip((np.float16(1) - values * np.float16(2)) * np.float16(4096), 0, 1)
    if not np.array_equal(sides, np.float16(values < np.float16(.5))):
        raise ValueError("le poids du côté n’est pas binaire pour tout instant FP16 entre 0 et 1")
    updates = {}
    for total, left, right, dims in [("/Add", "/Mul_2", "/Mul_3", [1, 3, 768, 1280]),
                                      ("/Add_1", "/Mul_4", "/Mul_5", [1, 16, 192, 320])]:
        a = matched(left, "Mul", ["/Clip", None])
        b = matched(right, "Mul", ["/Sub_1", None])
        node = matched(total, "Add", [left, right])
        chosen = (a if u < .5 else b)["ins"][1]
        if tensors[chosen]["dims"] != dims or tensors[node["outs"][0]]["dims"] != dims:
            raise ValueError("géométrie inattendue pour le côté choisi")
        updates[total] = {"op": "Identity", "ins": [chosen], "outs": node["outs"], "name": total + "/cote"}
    return {**graph, "nodes": [updates.get(n["name"], n) for n in graph["nodes"]]}


def run(args):
    raw = args.manifeste.read_bytes()
    if raw[:8] != b"KZMLIR01":
        raise ValueError("manifeste KZIR requis")
    length = int.from_bytes(raw[8:16], "little")
    graph = json.loads(raw[16:16+length])
    blob = raw[16+length:]
    candidate = specialisation(graph, blob, args.instant)
    out = args.sortie
    out.mkdir(parents=True, exist_ok=False)
    variants = ["direct", "cote"]
    for name, program in zip(variants, (graph, candidate)):
        description = json.dumps(program, separators=(",", ":")).encode()
        model = out / (name + ".kzir")
        model.write_bytes(raw[:8] + len(description).to_bytes(8, "little") + description + blob)
        module = out / (name + ".mlir")
        subprocess.run([args.frontal, model, module], check=True)
        if b"stablehlo.custom_call" in module.read_bytes():
            raise ValueError("appel externe présent dans la source")
    shape = [1, 7, 768, 1280]
    inputs = []
    for i, original in enumerate(args.paires):
        x = np.fromfile(original, dtype="<f2").reshape(shape)
        if not np.isfinite(x[:, :6]).all():
            raise ValueError("capture RVB non finie")
        x[:, 6] = args.instant
        name = f"paire{i}.fp16"
        x.tofile(out/name)
        inputs.append({"shape": shape, "file": name})
    case = {"variants": variants, "output": [1, 3, *shape[2:]], "inputs": inputs}
    (out/"case.json").write_text(json.dumps(case))
    with (out/"mesures.tsv").open("w") as log:
        subprocess.run([args.banc, "measure-fragment", args.plugin, out, str(args.passes), str(args.chauffe)],
                       stdout=log, stderr=subprocess.STDOUT, env=cuda_environment(args.plugin), check=True)
    stats = (out/"mesures.tsv").read_text()
    report = {"instant": args.instant, "rounds": [], "memory_bytes": {}, "manifeste": digest(args.manifeste)}
    records(args, stats, report, variants)
    plans = [Counter(convolution_plans(next(out.glob(v+".mlir.*.pjrt"))).values()) for v in variants]
    report["plans_cudnn"] = [plans[0].total(), plans[1].total(), (plans[0] & plans[1]).total()]
    a,b = [np.fromfile(out/(v+".fp16"), dtype="<f2") for v in variants]
    if a.size != 3*768*1280 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("sortie RVB FP16 invalide")
    report["comparaison"] = {"elements": a.size, "mots_distincts": int(np.count_nonzero(a.view("u2") != b.view("u2"))),
                             "max_abs": float(np.max(np.abs(a.astype("f4")-b.astype("f4"))))}
    result = json.dumps(report, ensure_ascii=False, indent=2)
    (out/"rapport.json").write_text(result+"\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifeste", "frontal", "banc", "plugin", "sortie"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--instant", type=float, required=True)
    p.add_argument("--paires", type=Path, nargs=2, required=True)
    p.add_argument("--passes", type=int, default=80)
    p.add_argument("--chauffe", type=int, default=30)
    args = p.parse_args()
    if not 0 < args.instant < 1 or args.passes < 2 or args.chauffe < 1:
        p.error("instant, chauffe ou nombre de passes invalide")
    with essai_exclusif():
        run(args)
