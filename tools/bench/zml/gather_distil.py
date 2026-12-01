#!/usr/bin/env python3
"""Rejoue le réseau DistilDRBA intégral. Seul le gather RGB central lit quatre voisins FP16."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from couche_span import cuda_environment, digest, records
from pjrt_hlo import extract, fields
from projection_distil import SHAPE, ints
from serie import essai_exclusif
from warp_final_rife import location, one


VARIANTS = ["partage", "voisins"]
RGB = [1, 3, 768, 1280]
RGB_HALF = "tensor<1x3x768x1280xf16>"
RGB_FLOAT = "tensor<1x3x768x1280xf32>"
WINDOW = "tensor<1x768x1280x3x2x2xf32>"
PAIR = "tensor<1x7x768x1280xf16>"
INDEX = "tensor<1x768x1280x2xi32>"


def modifie(source):
    lines = source.splitlines()
    entry = one((s for s in lines if "func.func @main(" in s), "entrée du graphe")
    if "module @kirari_motion {" not in lines or entry.count(PAIR) != 2 or not entry.endswith("-> " + RGB_HALF + " {"):
        raise ValueError("le module Distil du SDK, à deux paires et sortie RGB, est requis")
    # Les deux warps terminaux ont les mêmes formes ; on remonte jusqu'aux tranches d'entrée.
    def op(name, marker):
        loc = location(lines, name)
        i = one((i for i, line in enumerate(lines) if line.endswith("loc(" + loc + ")")
                 and marker in line), name + " " + marker)
        return i, lines[i].strip().split(" = ", 1)[0]

    _, raw = op("/Slice_1", f"stablehlo.slice %arg0 [0:1, 3:6, 0:768, 0:1280] : ({PAIR}) -> {RGB_HALF}")
    _, central = op("/Slice_1_output_0/cast32", f"stablehlo.convert {raw} : ({RGB_HALF}) -> {RGB_FLOAT}")
    _, added = op("/Add", "stablehlo.add ")
    _, projected = op("/Add", f"stablehlo.optimization_barrier {added} : {RGB_HALF} ")
    _, second = op("/Add_output_0/cast32", f"stablehlo.convert {projected} : ({RGB_HALF}) -> {RGB_FLOAT}")
    op("/GridSample_9", f'"stablehlo.gather"({second}, ')
    pos, result = op("/GridSample_8", f'"stablehlo.gather"({central}, ')
    line = lines[pos]
    required = ("offset_dims = [3, 4, 5]", "operand_batching_dims = [0]", "start_indices_batching_dims = [0]",
                "start_index_map = [2, 3], index_vector_dim = 3", "slice_sizes = array<i64: 1, 3, 2, 2>",
                f"({RGB_FLOAT}, {INDEX}) -> {WINDOW}")
    if not all(token in line for token in required) or "%voisins_rgb_centraux" in source:
        raise ValueError("la fenêtre bilinéaire attendue du warp central est absente ou déjà transformée")
    # Un seul usage du nouveau SSA nommé. Le résultat FP32 reprend le SSA du témoin ;
    # tous les axes, l'ordre des sommes, le masque et les deux conversions de sortie restent dans le module.
    name = "%voisins_rgb_centraux"
    half_window = WINDOW.replace("xf32>", "xf16>")
    lines[pos] = line.replace(result + " =", name + " =", 1).replace(f'"stablehlo.gather"({central},',
                            f'"stablehlo.gather"({raw},', 1).replace(RGB_FLOAT, RGB_HALF).replace(WINDOW, half_window)
    lines.insert(pos + 1, f"    {result} = stablehlo.convert {name} : ({half_window}) -> {WINDOW}"
                         ' loc("DistilDRBA/voisins_rgb_centraux_vers_fp32")')
    return "\n".join(lines) + "\n"


def leaves(shape):
    for tag, child in fields(shape):
        if tag == 4:
            yield from leaves(child)
    node = dict(fields(shape))
    if node.get(2) != 13:  # TUPLE
        yield node.get(2), list(ints(node.get(3, b"")))


def audit(cache, output):
    hlo = extract(cache)
    output.write_bytes(hlo)
    physical = []
    gathers = Counter()
    for tag, data in fields(hlo):
        if tag != 3:  # HloComputationProto
            continue
        computation = dict(fields(data))
        fused = computation.get(7, False)
        for key, value in fields(data):
            if key != 2:
                continue
            node = dict(fields(value))
            code = bytes(node[2]).decode()
            if code == "gather" and list(ints(node.get(34, b""))) == [1, 3, 2, 2]:
                scalar = dict(fields(node[3])).get(2)
                gathers[{10: "fp16", 11: "fp32"}.get(scalar, str(scalar))] += 1
            # Une valeur interne à une fusion est virtuelle. Une vue d'une valeur physique déjà
            # enregistrée ne la matérialise pas une seconde fois. Inspecter aussi les command buffers.
            if fused or code in {"parameter", "constant", "tuple", "get-tuple-element", "bitcast"}:
                continue
            for dtype, dims in leaves(node[3]):
                if dtype in (10, 11) and math.prod(dims) == math.prod(RGB):
                    physical.append({"calcul": bytes(computation[1]).decode(), "op": code,
                                     "nom": bytes(node[1]).decode(), "forme": dims,
                                     "type": "fp32" if dtype == 11 else "fp16",
                                     "octets": (4 if dtype == 11 else 2) * math.prod(dims)})
    return {"producteurs_taille_rgb": physical, "gathers_1x3x2x2": dict(gathers)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("module", "fixtures", "sortie"):
        parser.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--passes", type=int, default=100)
    parser.add_argument("--chauffe", type=int, default=15)
    a = parser.parse_args()
    if a.passes < 2 or a.chauffe < 1:
        parser.error("--passes >= 2 et --chauffe >= 1 requis")
    source = a.module.read_text()
    candidate = modifie(source)
    old = json.loads((a.fixtures / "rapport.json").read_text())
    if old["case"]["output"] != RGB or old["time"] != 0.25 or old["video_time_seconds"] != 2.0:
        raise ValueError("fixtures attendues du panoramique à 2 s et u=0,25")
    sha = {Path(p).name: (Path(p), h) for p,h in old["sha256"].items()}
    def verified(name, path=None):
        original, fingerprint = sha[name]
        path = path or original
        if digest(path) != fingerprint:
            raise ValueError(f"{path} a changé depuis le banc de projection")
        return path
    bench, plugin = verified("span_layer"), verified("libzml_cuda.so")
    spec = {"variants": VARIANTS, "output": RGB, "inputs": []}
    out = a.sortie
    out.mkdir(parents=True, exist_ok=False)
    for pair in ("paire0.fp16", "paire1.fp16"):
        src = verified(pair, a.fixtures / pair)
        if src.stat().st_size != 2 * math.prod(SHAPE):
            raise ValueError(f"paire incomplète dans {src}")
        shutil.copyfile(src, out / pair)
        spec["inputs"].append({"shape": SHAPE, "file": pair})
    for name, text in zip(VARIANTS, (source, candidate), strict=True):
        (out / (name + ".mlir")).write_text(text)
    (out / "case.json").write_text(json.dumps(spec))
    env = cuda_environment(plugin)
    with (out / "pjrt.tsv").open("w") as log:
        subprocess.run([bench, "measure-fragment", plugin, out, str(a.passes), str(a.chauffe)],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    info = {"rounds": [], "memory_bytes": {}, "hlo": {}, "case": spec, "chauffe": a.chauffe,
            "XLA_FLAGS": env.get("XLA_FLAGS"), "fixtures": str(a.fixtures), "module": str(a.module),
            "sha256": {p.name: digest(p) for p in (a.module, bench, plugin, out / "paire0.fp16", out / "paire1.fp16")}}
    records(a, (out / "pjrt.tsv").read_text(), info, VARIANTS)
    values = []
    for name in VARIANTS:
        [cache] = out.glob(name + ".mlir.*.0.pjrt")
        info["hlo"][name] = audit(cache, out / (name + ".hlo.pb"))
        values.append(np.fromfile(out / (name + ".fp16"), dtype="<f2").reshape(RGB))
    x, y = values
    finite = bool(np.isfinite(x).all() and np.isfinite(y).all() and np.any(x))
    diff = x.astype(np.float32) - y.astype(np.float32)
    info["qualité"] = {"fini_non_nul": finite, "valeurs": x.size,
                       "valeurs_fp16_différentes_bit_à_bit": int(np.count_nonzero(x.view("<u2") != y.view("<u2"))),
                       "max_abs": float(np.abs(diff).max()), "rms": float(np.sqrt(np.mean(diff*diff, dtype=np.float64)))}
    def full_rgb_fp32(name):
        return [v for v in info["hlo"][name]["producteurs_taille_rgb"] if v["type"] == "fp32"]
    before, after = map(full_rgb_fp32, VARIANTS)
    # Voir une référence réelle protège contre la fausse preuve d'un lecteur de HLO qui ignorerait les deux cartes.
    info["carte_RGB_FP32_disparue"] = any(v["forme"] == [1,768,1280,3] for v in before) and not after
    (out / "rapport.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: info[k] for k in ("rounds", "memory_bytes", "qualité", "carte_RGB_FP32_disparue")},
                     ensure_ascii=False, indent=2))
    if not finite or info["qualité"]["valeurs_fp16_différentes_bit_à_bit"] or not info["carte_RGB_FP32_disparue"]:
        raise SystemExit("Qualification refusée, voir le rapport JSON et les HLO des deux variantes.")


if __name__ == "__main__":
    with essai_exclusif():
        main()
