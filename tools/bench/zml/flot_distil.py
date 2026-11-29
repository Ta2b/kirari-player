"""Rejoue le réseau DistilDRBA entier avec les quatre composantes finales du flot groupées par pixel.

Le candidat matérialise les bits des quatre demi-flottants après Resize_24 et Mul_59.
Les warps RVB, le masque et tous les arrondis gardent les opérations de l'ONNX.
Le témoin et le candidat sont compilés dans le même client PJRT, puis rejoués en ABBA.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from colles_rife422_audit import arguments
from couche_span import cuda_environment, digest, records
from pjrt_hlo import executable_fields, extract, fields
from projection_distil import ints
from plans_cudnn import convolution_plans
from serie import essai_exclusif
from warp_final_rife import location, one

H, W = 1088, 1920
INPUT = [1, 7, H, W]
OUTPUT = [1, 3, H, W]
CHANNELS = f"tensor<1x4x{H}x{W}xf16>"
PIXELS = f"tensor<1x{H}x{W}x4xf16>"
WORD = f"tensor<1x{H}x{W}xui64>"


def pack_flow(source):
    lines = source.splitlines()
    head = one((s for s in lines if "func.func @main(" in s), "entrée DistilDRBA")
    if head.count(f"tensor<1x7x{H}x{W}xf16>") != 2 or not head.endswith(f"-> tensor<1x3x{H}x{W}xf16> {{"):
        raise ValueError("deux entrées à sept plans et une sortie RGB attendues")
    mul = location(lines, "/Mul_59")
    pos, value = one(((i, match[1]) for i, line in enumerate(lines) if
                      (match := re.fullmatch(rf"    (%\w+) = stablehlo\.multiply %\w+, %\w+ : {CHANNELS} loc\({mul}\)", line))),
                     "conversion de l'échelle du flot après Resize_24")
    readers = [s for s in lines[pos + 1:] if re.search(re.escape(value) + r'\b', s)]
    if len(readers) != 2 or any(f"stablehlo.slice {value} " not in s for s in readers):
        raise ValueError("les deux tranches XY finales sont requises")
    for start, end in [(0, 2), (2, 4)]:
        one((s for s in readers if f"[0:1, {start}:{end}, 0:{H}, 0:{W}]" in s), "tranche du warp")
    lines[pos] = lines[pos].replace(value + " =", "%flot_plans =", 1)
    lines[pos + 1:pos + 1] = [
        f"    %flot_pixel = stablehlo.transpose %flot_plans, dims = [0, 2, 3, 1] : ({CHANNELS}) -> {PIXELS}",
        f"    %flot_mot = stablehlo.bitcast_convert %flot_pixel : ({PIXELS}) -> {WORD}",
        f'    %flot_sauve = "stablehlo.optimization_barrier"(%flot_mot) : ({WORD}) -> {WORD} loc("DistilDRBA/flot_final_xyxy")',
        f"    %flot_lu = stablehlo.bitcast_convert %flot_sauve : ({WORD}) -> {PIXELS}",
        f"    {value} = stablehlo.transpose %flot_lu, dims = [0, 3, 1, 2] : ({PIXELS}) -> {CHANNELS}"]
    return "\n".join(lines) + "\n"


def final_fusion(executable):
    module = list(fields(extract(executable)))
    computations = {dict(fields(c))[5]: c for key, c in module if key == 3}
    entry = one((c for c in computations.values() if dict(fields(c))[1] == dict(module)[2]), "entrée HLO")
    instructions = {item[35]: item for k, v in fields(entry) if k == 2 and (item := dict(fields(v)))}
    result = instructions[dict(fields(entry))[6]]
    while result[2] in (b"bitcast", b"copy", b"reshape"):
        result = instructions[one(ints(result[36]), "valeur RGB")]
    if result[2] != b"fusion":
        raise ValueError("fusion terminale RGB absente")
    body = computations[one(ints(result[38]), "corps du warp")]
    ops = Counter(bytes(dict(fields(v))[2]).decode() for k, v in fields(body) if k == 2)
    return {"nom": bytes(result[1]).decode(), "instructions": ops.total(), "operations": dict(ops),
            "operandes": [bytes(instructions[i][1]).decode() for i in ints(result[36])]}


def allocations(executable):
    kernels = []
    for key, raw in executable_fields(executable):
        if key != 13:
            continue
        thunk = dict(fields(raw))
        if 36 not in thunk:
            continue
        args = arguments(thunk[36])
        # Toutes les formes grand format de la fin de réseau, y compris les résultats d'une fusion tuple.
        if args and any(H in a["shape"] and W in a["shape"] for a in args):
            kernels.append({"noyau": bytes(dict(fields(thunk[1]))[1]).decode(), "arguments": args})
    return kernels


def run(args):
    folder = args.sortie
    folder.mkdir(exist_ok=False)
    variants = ["direct", "flot"]
    program = pack_flow(args.module.read_text())
    (folder / "direct.mlir").symlink_to(args.module)
    (folder / "flot.mlir").write_text(program)
    case = {"variants": variants, "output": OUTPUT, "inputs": []}
    for index, path in enumerate(args.paires):
        if path.stat().st_size != np.prod(INPUT) * 2:
            raise ValueError("taille de l’entrée de lecture inattendue")
        name = f"pair{index}.fp16"
        (folder / name).symlink_to(path)
        case["inputs"].append({"file": name, "shape": INPUT})
    (folder / "case.json").write_text(json.dumps(case))
    env = cuda_environment(args.plugin)
    with essai_exclusif(), (folder / "mesures.tsv").open("w") as log:
        subprocess.run([args.banc, "measure-fragment", args.plugin, folder, str(args.passes), str(args.chauffe)],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    stats = {"rounds": [], "memory_bytes": {}, "sha256": {str(p): digest(p) for p in [args.module, args.plugin, args.banc, *args.paires]}}
    records(args, (folder / "mesures.tsv").read_text(), stats, variants)
    artifacts = [one(folder.glob(v + ".mlir.*.pjrt"), v) for v in variants]
    plans = [Counter(convolution_plans(exe).values()) for exe in artifacts]
    stats["fusion_finale"] = {v: final_fusion(e) for v, e in zip(variants, artifacts, strict=True)}
    stats["plans_cudnn"] = [p.total() for p in plans] + [(plans[0] & plans[1]).total()]
    (folder / "allocations.json").write_text(json.dumps({v: allocations(e) for v, e in zip(variants, artifacts, strict=True)}, indent=2))
    a, b = [np.fromfile(folder / (v + ".fp16"), dtype="<f2") for v in variants]
    if a.size != np.prod(OUTPUT) or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("sortie RGB incorrecte")
    stats["elements"] = a.size
    stats["mots_distincts"] = int(np.count_nonzero(a.view("u2") != b.view("u2")))
    stats["erreur_max"] = float(np.max(np.abs(a.astype("f4") - b.astype("f4"))))
    (folder / "rapport.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(stats["rounds"], stats["plans_cudnn"], stats["memory_bytes"], stats["mots_distincts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("module", "plugin", "banc", "sortie"):
        parser.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--paires", type=lambda s: Path(s).resolve(), nargs=2, required=True)
    parser.add_argument("--passes", type=int, default=80)
    parser.add_argument("--chauffe", type=int, default=15)
    options = parser.parse_args()
    if options.passes < 2 or options.chauffe < 1:
        parser.error("prévoir un préchauffage et au moins deux inférences")
    run(options)
