#!/usr/bin/env python3
"""Compare la tranche pair12 sur z=3 et sur trois canaux par pixel, aux formes réelles du lecteur."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess

from serie import essai_exclusif


def specialise(args):
    source = (args.root / "src/kernels/glsl/rife_frames.comp").read_text()
    left = "    input_planes.v[c * plane + i] = inside ? a.v[c * source_plane + j] : KIRARI_TENSOR(pc.black);\n"
    if source.count(left) != 1:
        raise ValueError("la formule d’écriture du RGB gauche a changé")
    glsl = args.out / "pair12_xy.comp"
    glsl.write_text(source.replace(left, ""))
    binary = args.out / "pair12_xy.spv"
    subprocess.run(["glslc", "--target-env=vulkan1.2", "-Werror", "-O", "-DKIRARI_TENSOR_F16",
                    "-I", str(args.root/"src/kernels/glsl"), "-o", str(binary), str(glsl)], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", str(binary)], check=True)
    assembly = subprocess.check_output(["spirv-dis", str(binary)], text=True)
    if sorted(re.findall(r"^\s*OpDecorate\s+%\S+\s+Binding\s+(\d+)\s*$", assembly, re.M)) != ["1", "2"]:
        raise ValueError("la variante doit lier seulement l’image RGB et pair12")
    (args.out/"pair12_xy.spvasm").write_text(assembly)
    return binary


def summaries(path):
    blocks = {}
    with path.open() as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if len(row) == 1 and "[vk_compute] [info] appareil créé" in row[0]:
                continue
            arm, rotation, group, sample, ns = row
            block = blocks.setdefault((arm, int(rotation), int(group)), [])
            if int(sample) != len(block):
                raise RuntimeError("indice d'estampille discontinu")
            block.append(float(ns)/1000)
    if len(blocks) != 20 or any(len(values) != 96 for values in blocks.values()):
        raise RuntimeError("série GPU incomplète")
    rows = []
    for slots in (1, 12):
        for arm in ("z", "xy"):
            selected = [values[16:] for (kind, n, group), values in sorted(blocks.items())
                        if kind == arm and n == slots and group >= 2]
            combined = sorted(x for block in selected for x in block)
            rows.append({"geometrie": arm, "tampons": slots, "medianes_bloc_us": [statistics.median(v) for v in selected],
                         "mediane_us": statistics.median(combined), "p95_us": combined[(len(combined)*95+99)//100-1]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--pair12", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rapport-seul", action="store_true", help="lire la capture déjà complète")
    args = parser.parse_args()
    if not args.rapport_seul:
        with essai_exclusif():
            args.out.mkdir(parents=True, exist_ok=False)
            shader = specialise(args)
            subprocess.run(["cmake", "-S", str(args.root), "-B", str(args.build)],check=True)
            subprocess.run(["cmake", "--build", str(args.build), "--target", "kirari_pair12_probe", "-j4"],check=True)
            runner = args.build/"src/gpu/zml/kirari_pair12_probe"
            with (args.out/"mesures.tsv").open("w") as out, (args.out/"appareil.log").open("w") as err:
                subprocess.run([runner,shader,args.pair12],check=True,stdout=out,stderr=err)
    rows = summaries(args.out/"mesures.tsv")
    z, xy = rows[2:]
    gain = z["mediane_us"] - xy["mediane_us"]
    follow = (gain >= 10 and gain / z["mediane_us"] >= .15 and
              max(xy["medianes_bloc_us"]) < min(z["medianes_bloc_us"]))
    report = {"resultats":rows, "qualite":"sept plans, trois RGB, bords noirs et quatre plans sentinelles identiques",
              "capture":str(args.pair12), "sha256_entree":hashlib.sha256(args.pair12.read_bytes()).hexdigest(),
              "gain_rotation_us":gain,"qualification_lecture_justifiee":follow,
              "critere":"Gain médian de 10 µs et 15 % en rotation, médianes de tous les blocs séparées.",
              "protocole":"12 allocations indépendantes ou une résidente. 96 commandes par bloc, ABBA deux fois après deux blocs de chauffe, 16 premières commandes de chaque bloc exclues. Même GPU et barrières."}
    (args.out/"rapport.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
