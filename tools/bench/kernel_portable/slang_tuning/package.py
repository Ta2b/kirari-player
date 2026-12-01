"""Prépare les convolutions réglées et les portes fusionnées de SPAN Balanced."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

from pack import pack


def fuse_gates(lines):
    result = []
    pending = None
    scratch = set()
    count = 0
    for row in lines:
        if row[0] == "kernel" and row[1] == "plain":
            result.append(["kernel", "fused_gate", "fused_gate.spv", row[3], row[4]])
        elif row[:2] == ["kernel", "gate"]:
            continue
        elif row[:2] == ["launch", "plain"]:
            if pending is not None or len(row) != 6:
                raise ValueError("Convolution avant porte invalide")
            pending = row
        elif row[:2] == ["launch", "gate"]:
            if pending is None or len(row) != 7 or pending[-1] != row[3]:
                raise ValueError("Liaison convolution et porte invalide")
            scratch.add(pending[-1])
            result.append(["launch", "fused_gate", *pending[2:5], row[2], *row[4:]])
            pending = None
            count += 1
        else:
            if pending is not None:
                raise ValueError("La porte doit suivre immédiatement sa convolution")
            result.append(row)
    if pending is not None or count != 8:
        raise ValueError("Huit portes doivent être fusionnées")
    used = {arg for row in result if row[0] == "launch" for arg in row[2:]}
    unused = scratch - used
    return [row for row in result if row[0] != "buffer" or row[1] not in unused]


def fuse_projection(lines, read_buffer):
    launches = [index for index, row in enumerate(lines) if row[0] == "launch"]
    gate_index, project_index, pixel_index = launches[-3:]
    gate, project, pixel = (lines[index] for index in (gate_index, project_index, pixel_index))
    if [row[1] for row in (gate, project, pixel)] != ["fused_gate", "project", "pixel"]:
        raise ValueError("La projection doit suivre la dernière porte et précéder le pixel shuffle")
    if len(launches) != 28 or len(gate) != 9 or len(project) != 9 or len(pixel) != 6:
        raise ValueError("Le plan Balanced fusionné doit avoir 28 lancements avant réécriture")
    image, conv_w, conv_b, skip, point_w, point_b, last = gate[2:]
    stem, projected_source, first, relu, project_w, project_b, projected_output = project[2:]
    if skip != last or last != projected_source or image != projected_output or pixel[2] != projected_output:
        raise ValueError("Les activations de la dernière porte et de la projection ne correspondent pas")

    parts = {}
    for name, labels, sizes in (
        ("fused_project_w", (conv_w, point_w, project_w), (12 * 64 * 64 * 2, 64 * 64 * 2, 256 * 64 * 2)),
        ("fused_project_b", (conv_b, point_b, project_b), (64 * 4,) * 3),
    ):
        data = [read_buffer(label) for label in labels]
        if [len(chunk) for chunk in data] != list(sizes):
            raise ValueError(f"Taille incorrecte des données de {name}")
        parts[name] = b"".join(data)
    combined = ["launch", "fused_project", image, *parts, skip, stem, first, relu, last]
    rewritten_pixel = [*pixel[:2], last, *pixel[3:]]
    result = []
    for index, row in enumerate(lines):
        if row[:2] == ["kernel", "project"]:
            gate_kernel, = [entry for entry in lines if entry[:2] == ["kernel", "fused_gate"]]
            result.extend(["buffer", name, str(len(data)), f"{name}.bin"] for name, data in parts.items())
            result.append(["kernel", "fused_project", "fused_project.spv", *gate_kernel[3:]])
        elif index == gate_index:
            result.append(combined)
        elif index == pixel_index:
            result.append(rewritten_pixel)
        elif index != project_index:
            result.append(row)
    obsolete = {conv_w, conv_b, point_w, point_b, project_w, project_b}
    live = {label for row in result if row[0] == "launch" for label in row[2:]}
    return [row for row in result if row[0] != "buffer" or row[1] not in obsolete - live], parts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("slang", type=Path, help="Paquet Slang du banc, avec plan.tsv")
    p.add_argument("poids", type=Path, help="Paquet Triton, poids originaux en KRSC")
    p.add_argument("sortie", type=Path)
    p.add_argument("--mode", choices=("direct", "winograd"), required=True)
    p.add_argument("--fuse-gates", action="store_true", help="Fusionner chaque 3×3 terminale avec sa porte")
    p.add_argument("--fuse-project", action="store_true", help="Fusionner aussi la projection avec la dernière porte")
    halo = p.add_mutually_exclusive_group()
    halo.add_argument("--pretransform-halo", action="store_true", help="Calculer les transformées une fois par tuile")
    halo.add_argument("--stream-halo", action="store_true", help="Paver les transformées par paires en mémoire partagée")
    p.add_argument("--slangc", default="slangc")
    args = p.parse_args()
    src = Path(__file__).resolve().parent
    wino = args.mode == "winograd"
    if args.fuse_gates and not wino:
        p.error("--fuse-gates requiert --mode winograd")
    if args.fuse_project and not args.fuse_gates:
        p.error("--fuse-project requiert --fuse-gates")
    if (args.pretransform_halo or args.stream_halo) and not wino:
        p.error("Le réglage du halo requiert --mode winograd")
    source = src / ("c64_winograd.slang" if wino else "c64_tuned.slang")
    options = (["-DCOLUMN_MAJOR=1"] if wino else
               ["-DTILE_WIDTH=32", "-DTILE_HEIGHT=8", "-DROWS_PER_WAVE=2",
                "-DREUSE_HALO=1", "-DCOL_MAJOR_FILTER=1"])
    if args.pretransform_halo:
        options.append("-DPRETRANSFORM_HALO=1")
    if args.stream_halo:
        options.append("-DSTREAM_HALO=1")
    args.sortie.mkdir(parents=True, exist_ok=True)
    lines = [line.split("\t") for line in (args.slang / "plan.tsv").read_text().splitlines()]
    body = [line for line in lines if line[:2] in (["launch", "relu"], ["launch", "plain"])]
    weights = {line[3] for line in body}
    if len(body) != 24 or len(weights) != len(body):
        raise ValueError("Les 24 convolutions et leurs poids doivent être distincts")
    if args.fuse_gates:
        lines = fuse_gates(lines)
    buffers = {row[1]: row[3] for row in lines if row[0] == "buffer"}

    def read_buffer(name):
        filename = buffers[name]
        if name in weights:
            return pack((args.poids / filename).read_bytes(), winograd=wino, colonne=True)
        return (args.slang / filename).read_bytes()

    merged = {}
    if args.fuse_project:
        lines, merged = fuse_projection(lines, read_buffer)
    for row in lines:
        if row[0] == "kernel" and row[1] in ("relu", "plain", "fused_gate", "fused_project"):
            row[4] = "135" if wino else "68"
            subprocess.run([args.slangc, source, "-entry", "main", "-target", "spirv", "-O3", *options,
                            f"-DBODY_RELU={int(row[1] == 'relu')}",
                            f"-DBODY_GATE={int(row[1] in ('fused_gate', 'fused_project'))}",
                            f"-DBODY_PROJECT={int(row[1] == 'fused_project')}",
                            "-o", args.sortie / row[2]], check=True)
        elif row[0] == "kernel":
            shutil.copyfile(args.slang / row[2], args.sortie / row[2])
        elif row[0] == "buffer" and row[3] != "-":
            target = args.sortie / row[3]
            if row[1] in merged:
                target.write_bytes(merged[row[1]])
            elif row[1] in weights:
                data = read_buffer(row[1])
                target.write_bytes(data)
                row[2] = str(len(data))
            else:
                shutil.copyfile(args.slang / row[3], target)
    (args.sortie / "plan.tsv").write_text("".join("\t".join(row) + "\n" for row in lines))
    names = {"plan.tsv", *(row[2] for row in lines if row[0] == "kernel"),
             *(row[3] for row in lines if row[0] == "buffer" and row[3] != "-")}
    with (args.sortie / "SHA256SUMS").open("w") as manifest:
        for name in sorted(names):
            with (args.sortie / name).open("rb") as asset:
                checksum = hashlib.file_digest(asset, "sha256").hexdigest()
            manifest.write(f"{checksum}  {name}\n")



if __name__ == "__main__":
    main()
