#!/usr/bin/env python3
"""Compare deux formulations ZML de l'appariement 36 × 60 sur le PJRT du lecteur.

--q et --k sont les cartes FP16 NCHW produites par le transformeur de la paire.
Le graphe du lecteur élargit ces valeurs et les opérations du matcher en FP32.
Le temps couvre un appel PJRT jusqu'à la disponibilité de son résultat GPU.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

import couche_span
import origine
import pjrt_hlo
from serie import essai_exclusif
from span_layer.memory import inspect_memory


H, W, C = 36, 60, 128
L = H * W
Q, K = "transformer/Transpose_3", "transformer/Transpose_4"


def value(node):
    return "/flownet/" + node + "_output_0"


def session(model):
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 1
    settings.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), settings, providers=["CPUExecutionProvider"])


def extract(pair, folder, features):
    model = onnx.load(pair)
    if len(model.graph.input) != 1 or model.graph.input[0].name != "frames":
        raise ValueError("entrée frames de la paire attendue")
    frames = model.graph.input[0].type.tensor_type
    if frames.elem_type != onnx.TensorProto.FLOAT16 or len(frames.shape.dim) != 4:
        raise ValueError("entrée de paire NCHW FP16 attendue")
    for dim, size in zip(frames.shape.dim, (1, 6, 1152, 1920), strict=True):
        if dim.HasField("dim_value") and dim.dim_value != size:
            raise ValueError("dimensions de la paire incompatibles avec 1152 × 1920")
        dim.dim_value = size
    # L'inférence des types de l'ONNX fournit les vraies frontières FP16 et les
    # noms nécessaires à l'extraction. Les dimensions internes issues de Reshape
    # dynamiques de PyTorch ne se propagent pas toujours dans ValueInfo.
    model = onnx.shape_inference.infer_shapes(model)
    info = {v.name: v.type.tensor_type for v in model.graph.value_info}
    for name, dims in ((Q, (1, C, H, W)), (K, (1, C, H, W)), ("Sub_2", (2, 2, H, W))):
        t = info[value(name)]
        if t.elem_type != onnx.TensorProto.FLOAT16:
            raise ValueError(f"{name} doit être FP16 dans l'ONNX livré")
        if t.HasField("shape") and len(t.shape.dim) == len(dims):
            for d, n in zip(t.shape.dim, dims, strict=True):
                if d.HasField("dim_value") and d.dim_value != n:
                    raise ValueError(f"{name} a une géométrie incompatible avec le matcher 36 × 60")
        t.ClearField("shape")
        for n in dims:
            t.shape.dim.add().dim_value = n
    extractor = onnx.utils.Extractor(model)
    inputs = [value(Q), value(K)]
    isolated = extractor.extract_model(inputs, [value("Sub_2")])
    onnx.checker.check_model(isolated)
    onnx.save(isolated, folder / "matcher.onnx")

    # Vérifier les arêtes numériques, y compris les permutations et la division
    # après le produit. Les producteurs de formes et de constantes restent dans
    # l'ONNX extrait. Ils seront évalués ci-dessous à la géométrie de lecture.
    chain = [
        ("Reshape_10", "Reshape", [Q, "Concat_15"]), ("Transpose_5", "Transpose", ["Reshape_10"]),
        ("Reshape_11", "Reshape", [K, "Concat_16"]), ("MatMul", "MatMul", ["Transpose_5", "Reshape_11"]),
        ("Reshape_12", "Reshape", ["MatMul", "Concat_17"]), ("Div_16", "Div", ["Reshape_12", "Cast_18"]),
        ("Reshape_18", "Reshape", ["Div_16", "Concat_25"]), ("Transpose_7", "Transpose", ["Reshape_18"]),
        ("Concat_26", "Concat", ["Reshape_18", "Transpose_7"]), ("Softmax", "Softmax", ["Concat_26"]),
        ("MatMul_1", "MatMul", ["Softmax", "Tile_2"]), ("Reshape_19", "Reshape", ["MatMul_1", "Concat_27"]),
        ("Transpose_8", "Transpose", ["Reshape_19"]), ("Sub_2", "Sub", ["Transpose_8", "Tile_1"]),
    ]
    nodes = {n.name: n for n in isolated.graph.node}
    for name, op, parents in chain:
        n = nodes["/flownet/" + name]
        if n.op_type != op or n.domain or list(n.input) != list(map(value, parents)) or list(n.output) != [value(name)]:
            raise ValueError(f"motif ONNX différent à {name}")
    for name, key, expected in (("Transpose_5", "perm", [0, 2, 1]), ("Transpose_7", "perm", [0, 2, 1]),
                                ("Transpose_8", "perm", [0, 3, 1, 2]), ("Concat_26", "axis", 0), ("Softmax", "axis", -1)):
        if {a.name: helper.get_attribute_value(a) for a in nodes["/flownet/" + name].attribute}.get(key) != expected:
            raise ValueError(f"attribut ONNX {key} inattendu pour {name}")
    feeds = dict(zip(inputs, features, strict=True))
    shapes = {"Concat_15": (1, C, L), "Concat_16": (1, C, L), "Concat_17": (1, H, W, H, W),
              "Concat_25": (1, L, L), "Concat_27": (2, H, W, 2)}
    constants = ["Cast_18", "Tile_2", "Tile_1", *shapes]
    sub = extractor.extract_model(inputs, list(map(value, constants)))
    divisor, coords, origin, *targets = session(sub).run(None, feeds)
    for (name, expected), target in zip(shapes.items(), targets, strict=True):
        # -1 dans les reshape PyTorch est une dimension déduite.
        actual = np.broadcast_to(np.uint8(0), (int(np.prod(expected)),)).reshape(tuple(target)).shape
        if actual != expected:
            raise ValueError(f"forme ONNX inattendue pour {name} : {actual}")
    if divisor.size != 1 or float(divisor.item()) != 11.3125 or any(t.dtype != np.float16 for t in (divisor, coords, origin)):
        raise ValueError("diviseur ou types ONNX inattendus")
    y, x = np.indices((H, W), dtype=np.float16)
    grid = np.stack((x, y))
    np.testing.assert_array_equal(origin, np.stack((grid, grid)))
    np.testing.assert_array_equal(coords, origin.reshape(2, 2, L).transpose(0, 2, 1))
    with (folder / "constantes.f16").open("wb") as stream:
        for t in (divisor, coords, origin):
            stream.write(t.astype("<f2", copy=False).tobytes())
    return divisor.item(), coords, origin, session(isolated).run(None, feeds)[0]


def oracle(features, divisor, coords, origin):
    q, k = (t.reshape(C, L).T.astype(np.float64) for t in features)
    scores = (q @ k.T) / divisor
    fields = []
    for matrix, xy, grid in zip((scores, scores.T), coords, origin, strict=True):
        p = np.exp(matrix - matrix.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        fields.append((p @ xy).T.reshape(2, H, W) - grid)
    return np.stack(fields)


def errors(sample, reference):
    delta = np.asarray(sample, np.float64) - np.asarray(reference, np.float64)
    if delta.shape != (2, 2, H, W) or not np.isfinite(delta).all():
        raise ValueError("flot non fini ou forme de sortie incorrecte")
    return {direction: {"rms_px": float(np.sqrt(np.mean(d*d))), "max_px": float(np.abs(d).max()),
                        "p99_px": float(np.percentile(np.abs(d), 99))}
            for direction, d in zip(("aller", "retour"), delta, strict=True)}


def score_products(cache, rows=L):
    """Localise la production des scores dans l'exécutable (y compris les GEMM de bibliothèque).

    Un split-K peut introduire une dimension supplémentaire de sommes partielles.
    Une même fusion appelée deux fois depuis l'ENTRY doit compter deux fois.
    """
    def packed(data):
        i = 0
        while i < len(data):
            number, i = pjrt_hlo.varint(data, i)
            yield number

    def arrays(shape):
        parts = list(pjrt_hlo.fields(shape))
        children = [v for k, v in parts if k == 4]
        if children:
            for child in children:
                yield from arrays(child)
        else:
            yield tuple(packed(dict(parts).get(3, b"")))

    fields = pjrt_hlo.fields
    module = list(fields(pjrt_hlo.extract(cache)))
    entry = bytes(dict(module)[2])
    computations = {dict(fields(v))[5]: v for k, v in module if k == 3}
    found = []

    def visit(comp, caller):
        instructions = (dict(fields(raw)) for field, raw in fields(comp) if field == 2)
        insts = {inst[35]: inst for inst in instructions}
        for inst in insts.values():
            op = bytes(inst[2]).decode()
            name = bytes(inst[1]).decode()
            target = bytes(inst.get(28, b"")).decode()
            if op == "dot" or (op == "custom-call" and ("gemm" in target.lower() or "matmul" in target.lower())):
                # XLA peut rembourrer les dimensions spatiales pour la GEMM.
                for dims in arrays(inst[3]):
                    seq = [i for i, d in enumerate(dims) if L <= d <= ((L + 127) // 128) * 128]
                    stripes = [i for i, d in enumerate(dims) if rows <= d <= ((rows + 127) // 128) * 128]
                    if any(i != j for i in seq for j in stripes):
                        item = {"entry": caller or name, "instruction": name, "op": target or op, "dims": dims}
                        if op == "dot":
                            lhs = insts[next(packed(inst[36]))]
                            lhs_dims = next(arrays(lhs[3]))
                            axes = packed(dict(fields(inst[30])).get(1, b""))
                            contracted = math.prod(lhs_dims[axis] for axis in axes)
                            item["macs_vs_one_product"] = math.prod(dims) * contracted / (rows * L * C)
                        found.append(item)
            for child in packed(inst.get(38, b"")):
                visit(computations[child], caller or name)

    visit(next(v for v in computations.values() if bytes(dict(fields(v))[1]) == entry), None)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("paire", "q", "k", "plugin", "sortie"):
        parser.add_argument("--" + key, type=lambda s: Path(s).absolute(), required=True)
    binaries = parser.add_mutually_exclusive_group(required=True)
    binaries.add_argument("--binaire", type=lambda s: Path(s).absolute())
    binaries.add_argument("--sdk", type=lambda s: Path(s).absolute())
    parser.add_argument("--bazel", default="bazel")
    parser.add_argument("--bazel-root", type=lambda s: Path(s).absolute())
    parser.add_argument("--bazel-arg", action="append", default=[])
    parser.add_argument("--bazel-startup-arg", action="append", default=[])
    parser.add_argument("--en-ligne", action="store_true", help="comparer le meilleur graphe scindé au softmax retour en trois bandes")
    parser.add_argument("--passes", type=int, default=80)
    parser.add_argument("--chauffe", type=int, default=15)
    args = parser.parse_args()
    if args.passes < 2 or args.chauffe < 1:
        parser.error("--passes >= 2 et --chauffe >= 1 sont requis")
    if args.sdk:
        bazel = shutil.which(args.bazel)
        if not bazel:
            parser.error("Bazel introuvable")
        args.bazel = str(Path(bazel).absolute())
    folder = args.sortie
    folder.mkdir(parents=True, exist_ok=False)
    features = [np.fromfile(p, "<f2").reshape(1, C, H, W) for p in (args.q, args.k)]
    if not all(np.isfinite(t).all() for t in features):
        raise ValueError("capture de caractéristiques non finie")
    divisor, coords, origin, ort_flow = extract(args.paire, folder, features)
    expected = oracle(features, divisor, coords, origin)
    for name, t in zip(("q", "k"), features, strict=True):
        t.astype("<f4").tofile(folder / (name + ".f32"))
    binary = args.binaire or couche_span.build(args, Path(__file__).resolve().parent)
    env = couche_span.cuda_environment(args.plugin)
    flags = env["XLA_FLAGS"]
    suffix = "-online" if args.en_ligne else ""
    variants = ["split", "online"] if args.en_ligne else ["stacked", "split"]
    with (folder / "tracage.log").open("w") as log:
        subprocess.run([binary, "emit-match" + suffix, folder / "constantes.f16", folder],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    with essai_exclusif(), (folder / "pjrt.tsv").open("w") as log:
        subprocess.run([binary, "measure-match" + suffix, args.plugin, folder, str(args.passes), str(args.chauffe)],
                       env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    report = {"shape_nchw": [1, C, H, W], "divisor": divisor, "XLA_FLAGS": flags,
              "warmup_per_round": args.chauffe, "rounds": [], "memory_bytes": {}, "hlo": {}, "allocations": {},
              "sha256": {str(p): couche_span.digest(p) for p in
                         (args.paire, args.q, args.k, folder / "matcher.onnx", folder / "constantes.f16", args.plugin, binary)}}
    couche_span.records(args, (folder / "pjrt.tsv").read_text(errors="replace"), report, variants)
    outputs = {}
    for name in variants:
        dots = 2 if name == "stacked" else 3
        [cache] = folder.glob(f"{name}.mlir.*.0.pjrt")
        audit = origine.audit(folder / (name + ".mlir"), cache, folder)
        if audit["stablehlo_custom_calls"] or audit["stablehlo_ops"].get("dot_general", 0) != dots:
            raise ValueError("appels externes ou nombre de produits inattendu dans le module tracé")
        report["hlo"][name] = audit
        audit["score_products"] = score_products(cache, rows=720 if name == "online" else L)
        report["allocations"][name] = inspect_memory(cache)
        outputs[name] = np.fromfile(folder / (name + ".f32"), "<f4").reshape(2, 2, H, W)
    ref, candidate = variants
    report["errors"] = {f"{candidate}_vs_{ref}": errors(outputs[candidate], outputs[ref]),
                        f"{ref}_vs_fp64": errors(outputs[ref], expected),
                        f"{candidate}_vs_fp64": errors(outputs[candidate], expected),
                        "onnx_fp16_vs_fp64": errors(ort_flow, expected)}
    # Tolérances en pixels de grille grossière. L'ONNX CPU arrondit en FP16 à
    # des endroits où le lecteur garde des intermédiaires FP32.
    usable = all(e["rms_px"] <= 0.01 and e["max_px"] <= 0.1 for key, directions in report["errors"].items()
                 if key != "onnx_fp16_vs_fp64" for e in directions.values())
    report["quality_pass"] = usable
    score_ops = {name: audit["score_products"] for name, audit in report["hlo"].items()}
    # Un split-K partage les 128 colonnes entre lots ; deux directions évaluées
    # séparément doublent les multiplications. Autoriser le padding de la GEMM.
    def one_product(name, ops):
        rows = 720 if name == "online" else L
        if name == "online":
            loops = report["allocations"][name]["loops"]
            if [x["trip_count"] for x in loops] != [L // rows]:
                return False
        return len(ops) == 1 and ops[0].get("macs_vs_one_product", math.prod(ops[0]["dims"]) / (rows * L)) < 1.5

    report["one_compiled_score_product_per_variant"] = all(one_product(name, ops) for name, ops in score_ops.items())
    (folder / "rapport.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(folder / "rapport.json")
    if not usable:
        raise SystemExit("écart de flot supérieur au seuil de 0,01 pixel RMS ou 0,1 pixel maximal")
    if not report["one_compiled_score_product_per_variant"]:
        raise SystemExit("inspecter le HLO : un produit de scores unique par variante n'a pas été identifié")


if __name__ == "__main__":
    main()
