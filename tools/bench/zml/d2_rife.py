#!/usr/bin/env python3
"""Extrait la colle D2 et sa première convolution du manifeste SDK FP16 de RIFE 4.22 lite ou 4.25.

Le témoin reprend le graphe tracé par le lecteur. Le candidat calcule au centre du carré de
quatre sites les neuf canaux indépendants du warp. Il conserve les poids, les warps et les flots.
Les deux cas acceptent les mêmes images, traits encodés et sorties des IFBlocks antérieurs.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np

import origine
from couche_span import build, cuda_environment, digest, records
from serie import essai_exclusif

MISSING = 0xffffffff


def read_case(path):
    raw = path.read_bytes()
    if raw[:8] != b"KZMLIR01":
        raise ValueError(f"{path} : manifeste SDK attendu")
    size, = struct.unpack_from("<Q", raw, 8)
    return json.loads(raw[16:16 + size]), raw[16 + size:]


def derive(original, payload, collapsed):
    graph = deepcopy(original)
    blob = bytearray(payload)
    tensors = graph["tensors"]
    original_nodes = graph["nodes"]
    groups = [n for n in original_nodes if n["op"] == "KirariIFBlock"]
    widths = [tensors[n["ins"][1]]["dims"][0] for n in groups]
    if widths not in ([96, 64, 32, 16], [96, 64, 48, 32, 16]) or graph["io"] != "f16":
        raise ValueError("groupes FP16 de RIFE 4.22 lite ou 4.25 requis")
    stage = len(groups) - 2
    first = groups[stage]
    source = groups[stage - 1]["outs"][0]
    weight, bias = first["ins"][1:3]
    frame, = graph["inputs"]
    n, planes, height, width = tensors[frame]["dims"]
    if n != 1 or planes != 11 or height % 8 or width % 8 or tensors[weight]["dims"] != [32, 28, 3, 3]:
        raise ValueError("la convolution D2 28→32 et l'entrée de lecture à onze plans sont requises")
    coarse = [1, 13, height // 4, width // 4]
    half = [1, 28, height // 2, width // 2]
    if tensors[source]["dims"] != coarse or tensors[first["ins"][0]]["dims"] != half:
        raise ValueError("formes des IFBlocks incompatibles avec la colle D2")

    by_output = {out: node for node in original_nodes for out in node["outs"]}

    def unwrap_cast(id):
        node = by_output.get(id)
        return node["ins"][0] if node and node["op"] == "Cast" else id

    def ancestor(id, opcode):
        node = by_output[unwrap_cast(id)]
        if node["op"] != opcode:
            raise ValueError(f"{opcode} attendu avant le bloc D2, obtenu {node['op']}")
        return node

    down = ancestor(first["ins"][0], "Resize")
    join = ancestor(down["ins"][0], "Concat")
    parts = join["ins"]
    if ([tensors[i]["dims"][1] for i in parts] != [6, 8, 1, 1, 8, 4]
            or down["f"] != [0.5, 0.5] or down["i"][:2] != [1, 0]):
        raise ValueError("assemblage ou réduction D2 différent du modèle mesuré")
    split = ancestor(parts[3], "Split")
    up = ancestor(split["ins"][0], "Resize")
    if (split["outs"][1:] != parts[3:5] or unwrap_cast(up["ins"][0]) != source
            or up["f"] != [4, 4] or up["i"][:2] != [1, 0]):
        raise ValueError("les neuf attributs doivent provenir du dernier IFBlock agrandi ×4")
    rgb = ancestor(parts[0], "Reshape")
    channels = ancestor(rgb["ins"][0], "Split")
    warp = ancestor(channels["ins"][0], "GridSample")
    table = unwrap_cast(warp["ins"][0])
    cuts = [frame, table, *(g["outs"][0] for g in groups[:stage])]
    if tensors[table]["dims"] != [2, 7, height, width] or any(tensors[i]["dtype"] != "f16" for i in cuts):
        raise ValueError("table RVB + encodeur ou type des entrées inattendu")

    def op(name, inputs, dims, dtype="f16", **attrs):
        out = len(tensors)
        tensors.append({"dims": dims, "dtype": dtype})
        original_nodes.append({"op": name, "name": f"D2/{name}/{out}", "ins": list(inputs), "outs": [out], **attrs})
        return out

    def cast(id, dtype):
        return op("Cast", [id], tensors[id]["dims"], dtype)

    def resize(id, magnification, template):
        sh = tensors[id]["dims"]
        shape = [*sh[:2], int(sh[2] * magnification), int(sh[3] * magnification)]
        extra = {"upsample_phases": True} if template.get("upsample_phases") else {}
        enlarged = op("Resize", [cast(id, "f32")], shape, "f32", i=template["i"],
                      f=[magnification, magnification], **extra)
        return cast(enlarged, "f16")

    x = first["ins"][0]
    if collapsed:
        # Ces neuf canaux passent du même voisinage grossier au carré 2×2 puis sont moyennés.
        # La valeur bilinéaire au centre est identique en réels. On déplace le seul arrondi FP16
        # entre les deux Resize, d'où la comparaison numérique des sorties de la convolution.
        shape = [1, 9, *coarse[2:]]
        def typ(dims):
            return "tensor<" + "x".join(map(str, dims)) + "xf16>"
        fragment = (f"module {{ func.func @main(%x: {typ(coarse)}) -> {typ(shape)} {{ "
                    f"%r = stablehlo.slice %x [0:1, 4:13, 0:{coarse[2]}, 0:{coarse[3]}] : "
                    f"({typ(coarse)}) -> {typ(shape)} return %r : {typ(shape)} }} }}").encode()
        selected = op("Slice", [source], shape, offset=len(blob), size=len(fragment))
        blob.extend(fragment)
        first15 = op("Concat", parts[:3], [1, 15, height, width], i=[1])
        x = op("Concat", [resize(first15, 0.5, down), resize(selected, 2, up), resize(parts[5], 0.5, down)],
               half, i=[1])

    output_dims = [1, 32, height // 4, width // 4]
    conv = op("Conv", [x, weight, bias], output_dims, i=[2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0])
    result = op("LeakyRelu", [conv], output_dims, f=[0.2])
    live = {result}
    keep = []
    for node in reversed(original_nodes):
        if not (set(node["outs"]) - set(cuts)) & live:
            continue
        if any(out in cuts for out in node["outs"]):
            raise ValueError("une coupe traverse un opérateur à sorties multiples")
        keep.append(node)
        live.update(i for i in node["ins"] if i != MISSING)
    keep.reverse()
    if not set(cuts) <= live:
        raise ValueError("une entrée de la colle D2 n'est pas utilisée")
    compact = bytearray()
    for id, t in enumerate(tensors):
        if id not in live:
            t.pop("offset", None)
            t.pop("size", None)
    for record in [*tensors, *keep]:
        if "offset" not in record:
            continue
        start, size = record["offset"], record["size"]
        chunk = blob[start:start + size]
        if len(chunk) != size:
            raise ValueError("données du modèle tronquées")
        record["offset"] = len(compact)
        compact.extend(chunk)
    graph.update(inputs=cuts, nodes=keep, outputs=[result])
    metadata = json.dumps(graph, separators=(",", ":"), ensure_ascii=False).encode()
    return b"KZMLIR01" + struct.pack("<Q", len(metadata)) + metadata + compact, graph


def inputs(graph, directory, captures):
    rng = np.random.default_rng(411)
    descriptions = []
    for k, id in enumerate(graph["inputs"]):
        spec = graph["tensors"][id]
        shape = spec["dims"]
        path = directory / f"arg-{k}.fp16"
        if captures:
            data = np.fromfile(captures / f"{id}.fp16", dtype="<f2").reshape(shape)
        else:
            data = rng.uniform(-0.75, 0.75, size=shape).astype("<f2")
            if k == 0:
                h, w = shape[-2:]
                data[:, :6] = rng.random(size=(1, 6, h, w), dtype=np.float32).astype("<f2")
                data[:, 6] = 0.5
                data[:, 7] = 2 * np.arange(w, dtype=np.float32) / (w - 1) - 1
                data[:, 8] = (2 * np.arange(h, dtype=np.float32) / (h - 1) - 1)[:, None]
                data[:, 9] = 2 / (w - 1)
                data[:, 10] = 2 / (h - 1)
                frames = data[:, :6].reshape(2, 3, h, w)
            elif k == 1:
                data[:, :3] = frames
        data.tofile(path)
        descriptions.append({"tensor": id, "shape": shape, "file": path.name})
    return descriptions


def measure(args, spec, binary):
    log = args.sortie / "pjrt.tsv"
    env = cuda_environment(args.plugin)
    with log.open("w") as stream:
        subprocess.run([binary, "measure-fragment", args.plugin, args.sortie, str(args.passes), str(args.chauffe)],
                       env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    report = {"case": spec, "plugin_sha256": digest(args.plugin), "runner_sha256": digest(binary),
              "frontal_sha256": digest(args.frontal), "XLA_FLAGS": env["XLA_FLAGS"], "warmup": args.chauffe,
              "rounds": [], "memory_bytes": {}, "hlo": {}}
    records(args, log.read_text(), report, spec["variants"])
    outputs = []
    for name in spec["variants"]:
        [cache] = args.sortie.glob(f"{name}.mlir.*.0.pjrt")
        audit = origine.audit(args.sortie / f"{name}.mlir", cache, args.sortie)
        if audit["stablehlo_custom_calls"]:
            raise ValueError(f"{name} contient un appel externe avant compilation")
        report["hlo"][name] = audit
        out = np.fromfile(args.sortie / f"{name}.fp16", dtype="<f2").reshape(spec["output"]).astype(np.float64)
        if not np.all(np.isfinite(out)):
            raise ValueError(f"{name} : sortie non finie")
        outputs.append(out)
    delta = outputs[0] - outputs[1]
    signal = np.mean(outputs[0] ** 2)
    if not signal:
        raise ValueError("sortie du témoin nulle")
    mse = np.mean(delta ** 2)
    report["quality"] = {"rmse": float(np.sqrt(mse)), "relative_l2": float(np.sqrt(mse / signal)),
                         "max_abs": float(np.max(np.abs(delta))), "equal_fraction": float(np.mean(delta == 0))}
    result = json.dumps(report, indent=2, ensure_ascii=False)
    (args.sortie / "rapport.json").write_text(result + "\n")
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifeste", type=Path, required=True, help=".mlir.kzir du lecteur")
    parser.add_argument("--frontal", type=Path, required=True, help="frontal Zig du lecteur")
    parser.add_argument("--sortie", type=Path, required=True, help="nouveau répertoire du microcas")
    parser.add_argument("--activations", type=Path, help="captures NCHW FP16 : fichiers ID.fp16 des entrées de coupe")
    runner = parser.add_mutually_exclusive_group()
    runner.add_argument("--banc", type=Path, help="binaire span_layer avec la commande measure-fragment")
    runner.add_argument("--sdk", type=Path, help="checkout du SDK pour construire le banc PJRT")
    parser.add_argument("--bazel", default="bazel")
    parser.add_argument("--bazel-root", type=Path)
    parser.add_argument("--bazel-startup-arg", action="append", default=[])
    parser.add_argument("--bazel-arg", action="append", default=[])
    parser.add_argument("--plugin", type=Path, help="greffon du lecteur utilisé pour chronométrer")
    parser.add_argument("--passes", type=int, default=100)
    parser.add_argument("--chauffe", type=int, default=15)
    args = parser.parse_args()
    if bool(args.sdk or args.banc) != bool(args.plugin) or args.passes < 2 or args.chauffe < 1:
        parser.error("la mesure requiert --plugin avec --sdk ou --banc, --passes >= 2 et --chauffe >= 1")
    for field in ("manifeste", "frontal", "sortie", "plugin", "sdk", "banc", "bazel_root"):
        if value := getattr(args, field):
            setattr(args, field, value.resolve())
    if args.sdk:
        executable = shutil.which(args.bazel)
        if not executable:
            parser.error(f"Bazel introuvable : {args.bazel}")
        args.bazel = str(Path(executable).resolve())
    args.sortie.mkdir(parents=True, exist_ok=False)
    original, payload = read_case(args.manifeste)
    for name in ("direct", "centre"):
        data, g = derive(original, payload, name == "centre")
        manifest = args.sortie / f"{name}.kzir"
        manifest.write_bytes(data)
        subprocess.run([args.frontal.resolve(), manifest, args.sortie / f"{name}.mlir"], check=True)
    spec = {"variants": ["direct", "centre"], "source": str(args.manifeste.resolve()),
            "source_sha256": hashlib.sha256(args.manifeste.read_bytes()).hexdigest(),
            "activations": str(args.activations) if args.activations else "synthétiques",
            "inputs": inputs(g, args.sortie, args.activations), "output": g["tensors"][g["outputs"][0]]["dims"]}
    (args.sortie / "case.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")
    if args.plugin:
        measure(args, spec, args.banc or build(args, Path(__file__).resolve().parent))


if __name__ == "__main__":
    with essai_exclusif():
        main()
