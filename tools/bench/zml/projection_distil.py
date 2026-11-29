#!/usr/bin/env python3
"""Mesure la projection FP16 entre image précédente et suivante dans le graphe DistilDRBA intégral.

Une seule barrière après l'addition garde le même ordre de multiplications et d'addition.
Le banc conserve les deux entrées de lecture, les trois consommateurs de la projection et la sortie RGB.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from couche_span import cuda_environment, digest, records
from pjrt_hlo import extract, fields, varint
from serie import essai_exclusif


SHAPE = [1, 7, 768, 1280]
RGB = "tensor<1x3x768x1280xf16>"
VARIANTS = ["direct", "partage"]


def projected_source(source):
    lines = source.splitlines()
    definitions = {}
    for i, line in enumerate(lines):
        match = re.match(r'^\s*(%\w+) = (.*)', line)
        if match:
            definitions[match[1]] = (i, match[2])
    if not any("func.func @main(" in line and line.count("tensor<1x7x768x1280xf16>") == 2 and
               line.endswith("-> " + RGB + " {") for line in lines):
        raise ValueError("les deux paires FP16 et la sortie RGB du vrai module de lecture sont requises")
    sources = []
    for arg, planes in [("%arg0", "0:3"), ("%arg1", "3:6")]:
        [rgb] = [ssa for ssa, (_, rhs) in definitions.items()
                 if rhs.startswith(f"stablehlo.slice {arg} [0:1, {planes}, 0:768, 0:1280]") and f"-> {RGB} " in rhs]
        sources.append(rgb)
    weighted = []
    for rgb in sources:
        matches = []
        for ssa, (_, rhs) in definitions.items():
            product = re.match(r'stablehlo\.multiply (%\w+), (%\w+) : ', rhs)
            if not product or rgb not in product.groups() or RGB not in rhs:
                continue
            alpha = next(x for x in product.groups() if x != rgb)
            broadcast = definitions[alpha][1]
            if broadcast.startswith("stablehlo.broadcast_in_dim ") and f"(tensor<1x1x1x1xf16>) -> {RGB}" in broadcast:
                matches.append(ssa)
        [value] = matches
        weighted.append(value)
    [total] = [ssa for ssa, (_, rhs) in definitions.items() if rhs.startswith(f"stablehlo.add {weighted[0]}, {weighted[1]} : {RGB} ")]
    pos = definitions[total][0]
    # Le nouveau SSA nommé n'affecte pas la numérotation des SSA anonymes MLIR.
    # Les anciens utilisateurs de l'addition gardent exactement leur identifiant.
    if "%projection_rgb_distil" in source:
        raise ValueError("le module contient déjà le candidat")
    lhs = "%projection_rgb_distil"
    lines[pos] = lines[pos].replace(total+" =", lhs+" =", 1)
    barrier = f'    {total} = "stablehlo.optimization_barrier"({lhs}) : ({RGB}) -> {RGB}'
    lines.insert(pos+1, barrier + ' loc("DistilDRBA/projection_rgb_partagee")')
    return "\n".join(lines)+"\n"


def ints(packed):
    pos = 0
    while pos < len(packed):
        n, pos = varint(packed, pos)
        yield n


def projection_buffers(cache):
    module = extract(cache)
    items = list(fields(module))
    computations = {dict(fields(v))[5]: v for k,v in items if k == 3}
    entry = next(v for v in computations.values() if bytes(dict(fields(v))[1]) == bytes(dict(items)[2]))
    def instructions(comp): return [dict(fields(v)) for k,v in fields(comp) if k == 2]
    def name(node): return bytes(node[1]).decode()
    def opcode(node): return bytes(node[2]).decode()
    ops = instructions(entry)
    by_id = {i[35]: i for i in ops}
    result = []
    for i in ops:
        if opcode(i) != "fusion":
            continue
        shape = dict(fields(i[3]))
        if shape.get(2) != 10 or sorted(x for x in ints(shape.get(3, b"")) if x != 1) != [3, 768, 1280]:
            continue
        inputs = [name(by_id[k]) for k in ints(i.get(36,b""))]
        if not any(x.startswith("Arg_") for x in inputs):
            continue
        [child] = ints(i[38])
        body = instructions(computations[child])
        consumers = [name(x) for x in ops if i[35] in ints(x.get(36,b""))]
        result.append({"fusion": name(i), "inputs": inputs, "consumers": consumers,
                       "operations": dict(Counter(opcode(x) for x in body)), "bytes": 5_898_240})
    return result, module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("module", "plugin", "banc", "sortie", "video"):
        parser.add_argument("--"+n, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--instant", type=float, default=2.0)
    parser.add_argument("--u", type=float, choices=(0.25, 0.75), default=0.25,
                        help="0,25 pour l'intermédiaire ×2 du lecteur, 0,75 pour l'autre côté du graphe")
    parser.add_argument("--passes", type=int, default=100)
    parser.add_argument("--chauffe", type=int, default=15)
    a = parser.parse_args()
    if a.passes < 2 or a.chauffe < 1:
        parser.error("--passes >= 2 et --chauffe >= 1 sont requis")
    source = a.module.read_text()
    candidate = projected_source(source)
    d = a.sortie
    d.mkdir(parents=True, exist_ok=False)
    for n, data in zip(VARIANTS, (source,candidate), strict=True):
        (d/(n+".mlir")).write_text(data)
    frames = subprocess.check_output(["ffmpeg","-v","error","-ss",str(a.instant),"-i",str(a.video),"-an","-frames:v","3",
                                     "-vf","scale=1280:720:flags=bilinear,pad=1280:768:0:24","-pix_fmt","rgb24","-f","rawvideo","-"])
    images = np.frombuffer(frames, np.uint8).reshape(3,768,1280,3).transpose(0,3,1,2).astype(np.float32)/255
    if np.array_equal(images[0], images[1]) or np.array_equal(images[1], images[2]):
        raise ValueError("trio contenant deux dessins successifs identiques, changer --instant")
    spec = {"variants": VARIANTS, "output":[1,3,768,1280], "inputs":[]}
    for i in range(2):
        pair = np.empty(SHAPE, dtype="<f2")
        pair[0,:3], pair[0,3:6], pair[0,6] = images[i], images[i+1], a.u
        path = d/f"paire{i}.fp16"
        pair.tofile(path)
        spec["inputs"].append({"shape":SHAPE,"file":path.name})
    (d/"case.json").write_text(json.dumps(spec))
    env = cuda_environment(a.plugin)
    with (d/"pjrt.tsv").open("w") as log:
        subprocess.run([a.banc,"measure-fragment",a.plugin,d,str(a.passes),str(a.chauffe)],env=env,
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    report = {"case": spec, "time": a.u, "video_time_seconds": a.instant, "rounds": [], "memory_bytes": {},
              "XLA_FLAGS": env.get("XLA_FLAGS"), "warmup_per_round": a.chauffe, "sources_RGB_FP16": {},
              "sha256": {str(p):digest(p) for p in (a.module,a.plugin,a.banc,d/"paire0.fp16",d/"paire1.fp16")}}
    records(a, (d/"pjrt.tsv").read_text(), report, VARIANTS)
    out = []
    for n in VARIANTS:
        [cache] = d.glob(n+".mlir.*.0.pjrt")
        rgb, hlo = projection_buffers(cache)
        (d/(n+".hlo.pb")).write_bytes(hlo)
        report["sources_RGB_FP16"][n] = rgb
        out.append(np.fromfile(d/(n+".fp16"), dtype="<f2").reshape(spec["output"]))
    if not all(np.isfinite(v).all() for v in out) or not np.any(out[0]):
        raise ValueError("sortie RGB non finie ou nulle")
    diff = out[1].astype(np.float32)-out[0].astype(np.float32)
    report["qualité"] = {"identique_fp16":bool(np.array_equal(out[0].view('u2'),out[1].view('u2'))),
                         "rms":float(np.sqrt(np.mean(diff*diff,dtype=np.float64))), "max_abs":float(np.abs(diff).max())}
    # Un changement de nom ou de découpage en command buffers peut masquer
    # la preuve à ce comptage de l'ENTRY. Le .hlo.pb reste alors la référence.
    projected = report["sources_RGB_FP16"]["partage"]
    report["projection_unique_physique_identifiée"] = any(
        p["operations"].get("multiply", 0) >= 2 and p["operations"].get("add", 0) >= 1
        and len(p["consumers"]) >= 2 for p in projected
    ) and not any(p["operations"].get("multiply", 0) == 1 and p["operations"].get("add", 0) == 0
                  and len(p["consumers"]) >= 2 for p in projected)
    result = json.dumps(report,indent=2,ensure_ascii=False)
    (d/"rapport.json").write_text(result+"\n")
    print(result)
    if not report["qualité"]["identique_fp16"]:
        raise SystemExit("Sortie FP16 différente, qualification numérique requise.")


if __name__ == "__main__":
    with essai_exclusif():
        main()
