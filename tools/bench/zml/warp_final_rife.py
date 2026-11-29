#!/usr/bin/env python3
"""Compare le chargement des quatre traits du dernier warp RIFE 4.22 lite sur RTX.

Le préfixe du StableHLO tracé par le SDK commence à l'entrée vidéo (11 plans)
et finit à l'activation suivant la première convolution du bloc 3. Les branches
D4 et D2 fournissent réellement le flot ultérieur dans les deux exécutables.
Seul le gather du bloc 3 change de représentation. Les calculs de coordonnées,
interpolations, poids, arrondis et la sortie à 28 canaux gardent leurs SSA.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from couche_span import cuda_environment, digest, records
from pjrt_hlo import cuda_cubins, executable_fields, extract, fields, varint
from serie import essai_exclusif


SHAPE = [1, 11, 768, 1280]
OUTPUT = [1, 16, 384, 640]
NAMES = ["direct", "traits64"]
TABLE = 27_525_120


def one(rows, explanation):
    rows = list(rows)
    if len(rows) != 1:
        raise ValueError(f"{explanation} : attendu une occurrence, trouvé {len(rows)}")
    return rows[0]


def location(lines, name):
    return one((m[1] for l in lines if (m := re.match(r'^(#loc\d+) = loc\("' + re.escape(name) + r'"\(', l))), name)



def op_locations(lines, name):
    """Le SDK écrit soit la location ONNX, soit le callee d'un callsite MLIR."""
    found = {location(lines, name)}
    calls = {}
    for line in lines:
        match = re.fullmatch(r'(#loc\d+) = loc\(callsite\((#loc\d+) at #loc\d+\)\)', line)
        if match:
            calls[match[1]] = match[2]
    while True:
        nested = {site for site, callee in calls.items() if callee in found}
        if nested <= found:
            return tuple("loc(" + loc + ")" for loc in found)
        found.update(nested)

def prefix(source):
    lines = source.splitlines()
    def conv(layer):
        name = f"/block3/conv0/conv0.{layer}/conv0.{layer}.0/Conv"
        suffixes = op_locations(lines, name)
        return one((i for i, l in enumerate(lines) if "stablehlo.convolution(" in l and l.rstrip().endswith(suffixes)), name)
    first, following = conv(0), conv(1)
    if "tensor<16x28x3x3xf16>" not in lines[first] or "stride = [2, 2]" not in lines[first] or following <= first:
        raise ValueError("convolution pleine résolution 28→16 du 4.22 lite attendue")
    result = re.search(r'stablehlo\.convolution\((%\w+),', lines[following])[1]
    definition = one((i for i in range(first, following) if lines[i].lstrip().startswith(result + " = ")), result)
    output = "tensor<1x16x384x640xf16>"
    if output not in lines[definition]:
        raise ValueError("sortie après le biais et LeakyReLU du bloc 3 attendue")
    entry = one((i for i,l in enumerate(lines) if "func.func @main(" in l), "entrée @main")
    if "tensor<1x11x768x1280xf16>" not in lines[entry]:
        raise ValueError("le préfixe exige la forme de lecture 720p à onze plans")
    lines[entry] = lines[entry].split(" -> ")[0] + " -> " + output + " {"
    end = one((i for i in range(following, len(lines)) if lines[i].lstrip().startswith("return ")), "sortie")
    return lines[:definition + 1] + [f"    return {result} : {output}"] + lines[end + 1:]


def substitute(lines):
    suffixes = op_locations(lines, "/GridSample_2")
    name = r"(%\w+)"
    positions = [i for i, l in enumerate(lines) if '"stablehlo.gather"' in l and l.rstrip().endswith(suffixes)]
    pos = one(positions, "gather terminal")
    line = lines[pos]
    last = re.search(r" (loc\(#loc\d+\))\s*$", line)[1]
    out, table, indices = re.search(name + r' = "stablehlo\.gather"\(' + name + ", " + name + r'\)', line).groups()
    dims = ("#stablehlo.gather<offset_dims = [3, 4, 5], operand_batching_dims = [0], "
            "start_indices_batching_dims = [0], start_index_map = [2, 3], index_vector_dim = 3>")
    if dims not in line or "indices_are_sorted = false" not in line or "slice_sizes = array<i64: 1, 7, 2, 2>" not in line:
        raise ValueError("un voisinage exact 2×2 des sept canaux avec un axe de lot est requis")
    def producer(ssa):
        return one((l for l in lines[:pos] if l.lstrip().startswith(ssa + " = ")), ssa)
    convert = producer(table)
    table16 = re.search(r'stablehlo\.convert ' + name + r' : \(tensor<2x7x768x1280xf16>\) -> tensor<2x7x768x1280xf32>', convert)
    if not table16:
        raise ValueError("cast FP16→FP32 de la table partagée absent")
    join = producer(table16[1])
    rgb, encoded = re.search(r'stablehlo\.concatenate ' + name + ", " + name +
                             r', dim = 1 : \(tensor<2x3x768x1280xf16>, tensor<2x4x768x1280xf16>\)', join).groups()
    if "stablehlo.add " not in producer(encoded):
        raise ValueError("les quatre caractéristiques doivent déjà inclure le biais FP16")
    # Vérifier la réutilisation effective de la table avant le dernier bloc.
    # D4 regroupe GridSample et Resize dans le frontal de production.
    for branch in ("/block1/Resize", "/GridSample_1"):
        branch_locations = op_locations(lines, branch)
        if not any('"stablehlo.gather"(' + table + ',' in l and l.rstrip().endswith(branch_locations) for l in lines[:pos]):
            raise ValueError(f"la table d'origine doit rester utilisée par {branch}")
    hw = "768x1280"
    def t(s): return "tensor<" + s + ">"
    rgb16, enc16 = t(f"2x3x{hw}xf16"), t(f"2x4x{hw}xf16")
    hwc = t(f"2x{hw}x4xf16")
    packed = t(f"2x{hw}xui64")
    grid = t(f"2x{hw}x2xi32")
    words = t(f"2x{hw}x2x2xui64")
    unpacked = t(f"2x{hw}x2x2x4xf16")
    def corners(c, dtype): return t(f"2x{hw}x{c}x2x2x{dtype}")
    def gather(x, input_type, output_type, dimension_numbers, sizes):
        return (f'"stablehlo.gather"({x}, {indices}) <{{dimension_numbers = {dimension_numbers}, '
                f'indices_are_sorted = false, slice_sizes = array<i64: {sizes}>}}> : ({input_type}, {grid}) -> {output_type}')
    packed_dims = ("#stablehlo.gather<offset_dims = [3, 4], operand_batching_dims = [0], "
                   "start_indices_batching_dims = [0], start_index_map = [1, 2], index_vector_dim = 3>")
    # L'ancienne sortie SSA conserve exactement son type. Le reste de la chaîne
    # (tranches des voisins, calcul FP32 et protection contre les NaN) reste identique.
    ops = [
        f"%traits_nhwc = stablehlo.transpose {encoded}, dims = [0, 2, 3, 1] : ({enc16}) -> {hwc}",
        f"%traits_mots = stablehlo.bitcast_convert %traits_nhwc : ({hwc}) -> {packed}",
        "%traits_voisins = " + gather("%traits_mots", packed, words, packed_dims, "1, 2, 2"),
        f"%traits_valeurs = stablehlo.bitcast_convert %traits_voisins : ({words}) -> {unpacked}",
        f"%traits_canaux = stablehlo.transpose %traits_valeurs, dims = [0, 1, 2, 5, 3, 4] : ({unpacked}) -> {corners(4,'f16')}",
        "%rgb_voisins = " + gather(rgb, rgb16, corners(3,"f16"), dims, "1, 3, 2, 2"),
        f"%voisins16 = stablehlo.concatenate %rgb_voisins, %traits_canaux, dim = 3 : "
        f"({corners(3,'f16')}, {corners(4,'f16')}) -> {corners(7,'f16')}",
        f"{out} = stablehlo.convert %voisins16 : ({corners(7,'f16')}) -> {corners(7,'f32')}",
    ]
    return lines[:pos] + [f"    {op} {last}" for op in ops] + lines[pos + 1:]


def input_pair(args, destination):
    if args.entree:
        if args.entree.stat().st_size != np.prod(SHAPE) * 2:
            raise ValueError("capture [1,11,768,1280] FP16 requise")
        shutil.copyfile(args.entree, destination)
        return
    cmd = ["ffmpeg", "-v", "error", "-ss", str(args.instant), "-i", str(args.video), "-an", "-frames:v", "2",
           "-vf", "scale=1280:720:flags=bilinear,pad=1280:768:0:24", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    video = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    frames = np.frombuffer(video, np.uint8).reshape(2, 768, 1280, 3)
    if np.array_equal(frames[0], frames[1]):
        raise ValueError("cette paire vidéo contient deux images identiques, changer --instant")
    x = np.empty(SHAPE, dtype="<f2")
    x[0,:6] = (frames.transpose(0,3,1,2).reshape(6,768,1280).astype(np.float32) / 255)
    x[0,6] = 0.5
    x[0,7] = 2*np.arange(1280, dtype=np.float32)/1279-1
    x[0,8] = (2*np.arange(768, dtype=np.float32)/767-1)[:,None]
    x[0,9] = 2/1279
    x[0,10] = 2/767
    x.tofile(destination)


def sizes(shape):
    raw = dict(fields(shape)).get(3, b"")
    out = []
    pos = 0
    while pos < len(raw):
        n, pos = varint(raw, pos)
        out.append(n)
    return out


def audit(cache, path, disassembler):
    # Suivre les véritables tranches passées aux noyaux compilés. Deux tranches
    # de même taille à des offsets différents comptent comme deux surfaces.
    table_users = {}
    kernel_args = {}
    terminal = set()
    for tag, value in executable_fields(cache):
        if tag != 13:
            continue
        thunk = dict(fields(value))
        if 36 not in thunk:
            continue
        annotation = bytes(dict(fields(thunk[1]))[1]).decode()
        argv = []
        table_slices = set()
        for field, a in fields(thunk[36]):
            if field != 1:
                continue
            arg = dict(fields(a))
            slice_ = dict(fields(arg[1]))
            dims = sizes(arg[2])
            size = slice_.get(2, 0)
            offset = slice_.get(1, 0)
            alloc = slice_.get(3, 0)
            argv.append({"shape": dims, "bytes": size, "allocation": alloc, "offset": offset})
            if sorted(dims) == [2, 7, 768, 1280] and size == TABLE:
                table_slices.add(f"{alloc}@{offset}")
        if not argv:
            continue
        result = sorted(argv[-1]["shape"])
        stages = {(2, 7, 768, 1280): "production", (1, 28, 192, 320): "D4",
                  (1, 28, 384, 640): "D2", (1, 28, 768, 1280): "D1"}
        for address in table_slices:
            table_users.setdefault(address, []).append({"kernel": annotation, "role": stages.get(tuple(result), "autre")})
        if result == [1, 28, 768, 1280] and argv[-1]["bytes"] == 2*768*1280*28:
            terminal.add(annotation)
            kernel_args[annotation] = argv
    loads = {}
    for annotation, symbol, cubin in cuda_cubins(cache):
        if annotation not in terminal:
            continue
        binary = path / (cache.name + "." + symbol + ".cubin")
        binary.write_bytes(cubin)
        assembly = subprocess.check_output([disassembler, "-sass", binary], text=True)
        binary.with_suffix(".sass").write_text(assembly)
        loads[annotation] = dict(Counter(re.findall(r"\b(LDG\.E(?:\.\w+)*|STG\.E(?:\.\w+)*)\s", assembly)))
    return {"seven_channel_slices_and_kernel_uses": table_users, "terminal_kernel_arguments": kernel_args,
            "terminal_static_load_store_opcodes": loads}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("module", "plugin", "banc", "sortie"):
        parser.add_argument("--"+n, type=lambda s: Path(s).resolve(), required=True)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--entree", type=Path, help="capture FP16 de l'entrée du lecteur, 11 plans")
    data.add_argument("--video", type=Path, help="extraire deux images de la vidéo, puis recalculer les activations avec le modèle réel")
    parser.add_argument("--instant", type=float, default=2.0)
    parser.add_argument("--cuobjdump", default="cuobjdump")
    parser.add_argument("--passes", type=int, default=100)
    parser.add_argument("--chauffe", type=int, default=15)
    a = parser.parse_args()
    disassembler = shutil.which(a.cuobjdump)
    if not disassembler or a.passes < 2 or a.chauffe < 1:
        parser.error("cuobjdump, au moins deux passes et une passe de chauffe sont requis")
    original = prefix(a.module.read_text())
    candidate = substitute(original)
    d = a.sortie
    d.mkdir(parents=True, exist_ok=False)
    for name, lines in zip(NAMES, [original, candidate], strict=True):
        (d / f"{name}.mlir").write_text("\n".join(lines)+"\n")
    input_pair(a, d/"entree.fp16")
    spec = {"variants": NAMES, "inputs": [{"shape": SHAPE, "file": "entree.fp16"}], "output": OUTPUT}
    (d/"case.json").write_text(json.dumps(spec))
    env = cuda_environment(a.plugin)
    with (d/"pjrt.tsv").open("w") as log:
        subprocess.run([a.banc, "measure-fragment", a.plugin, d, str(a.passes), str(a.chauffe)], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    report = {"case": spec, "XLA_FLAGS": env.get("XLA_FLAGS"), "warmup_per_round": a.chauffe, "rounds": [],
              "memory_bytes": {}, "allocations_and_sass": {}, "input_source": str(a.entree or a.video),
              "video_time_seconds": None if a.entree else a.instant, "sha256": {}}
    for path in (a.module, a.plugin, a.banc, d/"entree.fp16", d/"direct.mlir", d/"traits64.mlir"):
        report["sha256"][str(path)] = digest(path)
    records(a, (d/"pjrt.tsv").read_text(), report, NAMES)
    for name in NAMES:
        cache = one(d.glob(name+".mlir.*.0.pjrt"), name)
        (d / (name+".hlo.pb")).write_bytes(extract(cache))
        report["allocations_and_sass"][name] = audit(cache, d, disassembler)
    values = [np.fromfile(d/(n+".fp16"), dtype="<f2").reshape(OUTPUT) for n in NAMES]
    if not all(np.isfinite(v).all() for v in values) or not np.any(values[0]):
        raise ValueError("activation du préfixe non finie ou nulle")
    diff = values[0].astype(np.float32) - values[1].astype(np.float32)
    report["qualité"] = {"identique_fp16": bool(np.array_equal(values[0].view('u2'), values[1].view('u2'))),
                         "rms": float(np.sqrt(np.mean(diff*diff, dtype=np.float64))), "max_abs": float(np.max(np.abs(diff)))}
    base = report["allocations_and_sass"]["direct"]
    alt = report["allocations_and_sass"]["traits64"]
    # Producteur + trois consommateurs vs producteur + D4/D2. Un changement
    # de fusion peut empêcher cette preuve. Le rapport le signale explicitement.
    def roles(variant):
        return [{use["role"] for use in uses} for uses in variant["seven_channel_slices_and_kernel_uses"].values()]
    report["table_partagee_observee"] = {
        "direct": any({"production", "D4", "D2", "D1"} <= used for used in roles(base)),
        "traits64": any({"production", "D4", "D2"} <= used for used in roles(alt))}
    report["candidat_lit_table_7_au_dernier_warp"] = any("D1" in used for used in roles(alt))
    report["assemblage_28_observe"] = {n: bool(r["terminal_static_load_store_opcodes"])
                                        for n,r in report["allocations_and_sass"].items()}
    output = json.dumps(report, ensure_ascii=False, indent=2)
    (d/"rapport.json").write_text(output+"\n")
    print(output)
    if not all(report["table_partagee_observee"].values()) or not all(report["assemblage_28_observe"].values()):
        raise SystemExit("Profil incomplet : vérifier la préparation et la table partagée dans le HLO avant comparaison.")
    if not report["qualité"]["identique_fp16"]:
        raise SystemExit("La sortie du préfixe diffère en FP16 : vérifier les arrondis et les plans de convolution.")


if __name__ == "__main__":
    with essai_exclusif():
        main()
