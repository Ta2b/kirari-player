"""Prépare les sept shaders Metal et leurs poids KRSC pour le SPAN Balanced de macOS."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("slang", type=Path, help="Paquet Slang original avec plan.tsv")
    p.add_argument("poids", type=Path, help="Paquet des poids originaux en KRSC")
    p.add_argument("sortie", type=Path)
    p.add_argument("--slangc", default="slangc")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.sortie.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, SLANGC=args.slangc)
    subprocess.run(["bash", root / "slang_span/build.sh", args.sortie, args.poids, "metal"],
                   env=env, check=True)
    for name, activation in (("relu", 1), ("plain", 0)):
        subprocess.run([args.slangc, root / "c64.slang", "-target", "metal", "-entry", "main", "-O3",
                        "-DMATRIX_M=8", "-DMATRIX_N=8", "-DMATRIX_K=8", "-DCHANNEL_PAD=8",
                        f"-DBODY_RELU={activation}", "-o", args.sortie / (name + ".metal")], check=True)
    rows = [line.split("\t") for line in (args.slang / "plan.tsv").read_text().splitlines()]
    if rows[0][0] != "span-slang-v1":
        raise ValueError("Un plan SPAN Balanced Slang est attendu")
    rows[0][0] = "span-slang-metal-v1"
    assets = {"plan.tsv"}
    convolution = ("image", "weights", "bias", "outputImage")
    expected = {
        "unshuffle": ("rgb", "packed"),
        "stem": convolution, "relu": convolution, "plain": convolution, "pixel": convolution,
        "gate": ("skip", "residual", "weights", "bias", "outputImage"),
        "project": ("stem", "last", "first", "relu", "weights", "bias", "outputImage"),
    }

    for row in rows[1:]:
        if row[0] == "kernel":
            _, name, _, _, _ = row
            row[2] = name + ".metal"
            if name in ("plain", "relu"):
                row[3] = "60"
                row[4] = "135"
            program = (args.sortie / row[2]).read_text()
            entry, = re.findall(r"^\[\[kernel\]\] void main_0\((.*)\)$", program, re.M)
            binding, = re.findall(r"Size_\d+ constant\*\s+size_\d+ \[\[buffer\((\d+)\)\]\]", entry)
            count = {len(line) - 2 for line in rows if line[:2] == ["launch", name]}
            used, = count
            slots = {int(slot): param for param, slot in
                     re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)_\d+ \[\[buffer\((\d+)\)\]\]", entry)}
            if sorted(slots) != list(range(used + 1)) or slots.pop(int(binding)) != "size" or (
                tuple(slots[i] for i in sorted(slots)) != expected[name]
            ):
                raise ValueError(f"ABI Metal inattendue pour {name}")
            row.append(binding)
            assets.add(row[2])
        if row[0] == "buffer" and row[3] != "-":
            source = args.poids / row[3]
            if source.stat().st_size != int(row[2]):
                raise ValueError(f"Taille de poids inattendue : {source}")
            shutil.copyfile(source, args.sortie / row[3])
            assets.add(row[3])
    (args.sortie / "plan.tsv").write_text("".join("\t".join(row) + "\n" for row in rows))
    with (args.sortie / "SHA256SUMS").open("w") as manifest:
        for name in sorted(assets):
            with (args.sortie / name).open("rb") as asset:
                manifest.write(f"{hashlib.file_digest(asset, 'sha256').hexdigest()}  {name}\n")


if __name__ == "__main__":
    main()
