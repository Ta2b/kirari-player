#!/usr/bin/env python3
"""Compare la coupe locale au quart de la paire GMFlow Union du lecteur et sa formulation matricielle ZML.

Les entrées q/k/initial sont les cartes NCHW FP16 capturées entre le transformeur et le
matcher. Les deux graphes conservent le calcul intermédiaire FP32 choisi pour la paire ZML.
L'ONNX distribué, calculé par ONNX Runtime, fournit un second point de comparaison.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import onnx

from appariement_gmflow import session, value
from couche_span import digest
from d2_rife import measure
from serie import essai_exclusif


CUTS = list(map(value, ("transformer_1/Transpose_3", "transformer_1/Transpose_4", "Mul_16")))
OUTPUT = value("Add_28")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_features(path, h, w):
    features = []
    for name, channels in (("q", 128), ("k", 128), ("initial", 2)):
        a = np.fromfile(path / (name + ".f16"), "<f2").reshape(2, channels, h, w)
        require(np.isfinite(a).all(), f"entrée {name} non finie")
        features.append(a)
    return dict(zip(CUTS, features, strict=True))


def flow_errors(sample, reference):
    require(sample.shape == reference.shape and sample.shape[:2] == (2, 2), "forme de flot incompatible")
    delta = sample.astype(np.float64) - reference
    require(np.isfinite(delta).all(), "flot non fini")
    return {direction: {"rms_px": float(np.sqrt(np.mean(d*d))), "max_px": float(np.abs(d).max()),
                        "p99_px": float(np.percentile(np.abs(d), 99))}
            for direction, d in zip(("aller", "retour"), delta, strict=True)}


def extract(pair, feeds, folder):
    _, _, h, w = feeds[CUTS[0]].shape
    g = onnx.load(pair)
    require([i.name for i in g.graph.input] == ["frames"], "paire Union avec entrée frames attendue")
    tensor = g.graph.input[0].type.tensor_type
    require(tensor.elem_type == onnx.TensorProto.FLOAT16 and len(tensor.shape.dim) == 4, "paire FP16 NCHW requise")
    # Dans l'export s05, image / 2 puis échelle GMFlow 0,5 et carte du transformeur / 4.
    for dim, size in zip(tensor.shape.dim, (1, 6, 16 * h, 16 * w), strict=True):
        require(not dim.HasField("dim_value") or dim.dim_value == size, "dimensions de lecture incompatibles")
        dim.dim_value = size
    g = onnx.shape_inference.infer_shapes(g)
    types = {v.name: v.type.tensor_type for v in g.graph.value_info}
    for name in [*CUTS, OUTPUT]:
        t = types[name]
        require(t.elem_type == onnx.TensorProto.FLOAT16, f"frontière {name} attendue en FP16")
        dims = feeds[CUTS[2] if name == OUTPUT else name].shape
        if t.HasField("shape"):
            require(len(t.shape.dim) == len(dims) and all(not d.HasField("dim_value") or d.dim_value == k
                        for d, k in zip(t.shape.dim, dims)), f"déclaration de forme inattendue pour {name}")
        t.ClearField("shape")
        for size in dims:
            t.shape.dim.add().dim_value = size
    ex = onnx.utils.Extractor(g)
    model = ex.extract_model(CUTS, [OUTPUT])
    onnx.save(model, folder / "local.onnx")
    by_name = {n.name: n for n in model.graph.node}
    writer = {o: n for n in model.graph.node for o in n.output}

    def node(name, op, ins=None):
        n = by_name["/flownet/" + name]
        require(n.op_type == op and (ins is None or list(n.input) == list(map(value, ins))), f"{name} inattendu")
        return n

    cat = node("Concat_62", "Concat")
    require(len(cat.input) == 81 and onnx.helper.get_attribute_value(cat.attribute[0]) == 1, "81 sites attendus")
    pad = node("Pad", "Pad")
    require(pad.input[0] == CUTS[1] and (len(pad.input) < 3 or not pad.input[2]) and
            onnx.helper.get_attribute_value(pad.attribute[0]) == b"constant", "padding des clés incompatible")
    checks = {pad.input[1]: [0, 0, 4, 4, 0, 0, 4, 4]}
    for j, score in enumerate(cat.input):
        red = writer[score]
        prod = writer[red.input[0]]
        require(red.op_type == "ReduceSum" and onnx.helper.get_attribute_value(red.attribute[0]) == 1
                and prod.op_type == "Mul" and prod.input[0] == CUTS[0], f"corrélation inattendue au site {j}")
        checks[red.input[1]] = [1]
        xs = writer[prod.input[1]]
        ys = writer[xs.input[0]]
        require(xs.op_type == ys.op_type == "Slice" and ys.input[0] == pad.output[0], f"voisin inattendu {j}")
        for n, off, end, axis in ((ys, j // 9, h + j // 9, 2), (xs, j % 9, w + j % 9, 3)):
            for name, expect in zip(n.input[1:], (off, end, axis, 1), strict=True):
                checks[name] = [expect]
    for name, op, ins in (("Transpose_16", "Transpose", ["Reshape_41"]), ("Div_31", "Div", ["Transpose_16", "Cast_57"]),
                          ("Where", "Where", ["Cast_58", "Constant_674", "Div_31"]), ("Softmax_1", "Softmax", ["Where"]),
                          ("Cast_59", "Cast", ["Unsqueeze_211"]), ("MatMul_2", "MatMul", ["Cast_59", "Add_11"]),
                          ("Sub_7", "Sub", ["Transpose_17", "Cast_52"]), ("Cast_60", "Cast", ["Sub_7"]),
                          ("Add_28", "Add", ["Mul_16", "Cast_60"])):
        node(name, op, ins)
    for name, expected in (("Softmax_1", -1), ("Cast_59", 1), ("Cast_60", 10)):
        require(onnx.helper.get_attribute_value(by_name["/flownet/" + name].attribute[0]) == expected,
                f"attribut inattendu pour {name}")
    extra = list(map(value, ("Cast_57", "Constant_674", "Cast_52", "Add_11", "Cast_58")))
    names = [OUTPUT, *extra, *checks]
    # Certains exporteurs omettent les ValueInfo des initialiseurs d'axes.
    for param in g.graph.initializer:
        if param.name in checks and param.name not in types:
            g.graph.value_info.append(onnx.helper.make_tensor_value_info(param.name, param.data_type, list(param.dims)))
    probed = onnx.utils.Extractor(g).extract_model(CUTS, names)
    actual = dict(zip(names, session(probed).run(names, feeds), strict=True))
    for name, expected in checks.items():
        np.testing.assert_array_equal(actual[name], expected, err_msg=name)
    divisor, invalid, origin, coords, mask = (actual[name] for name in extra)
    require(divisor.dtype == invalid.dtype == np.float16 and float(divisor.item()) == 11.3125 and
            float(invalid.item()) == -10000, "échelle ou masque FP16 inattendus")
    y, x = np.indices((h, w), dtype=np.float32)
    base = np.stack((x, y))
    np.testing.assert_array_equal(origin, np.broadcast_to(base, (2, 2, h, w)))
    centers = base.transpose(1, 2, 0).reshape(1, h*w, 1, 2)
    offsets = np.array([(cx, cy) for cy in range(-4, 5) for cx in range(-4, 5)], np.float32)
    absolute = np.broadcast_to(centers + offsets, (2, h*w, 81, 2))
    np.testing.assert_array_equal(coords, absolute)
    outside = np.any((absolute < 0) | (absolute >= [w, h]), axis=-1)
    np.testing.assert_array_equal(mask, outside)
    reference = actual[OUTPUT]
    require(reference.shape == (2, 2, h, w) and np.isfinite(reference).all(), "sortie ONNX invalide")
    reference.astype("<f2").tofile(folder / "onnx.fp16")
    return reference


def build(args):
    here = Path(__file__).resolve().parent
    destination = args.sdk / "kirari_match_local_bench"
    destination.mkdir(exist_ok=True)
    for src in (here / "gmflow_local/BUILD.bazel", here / "gmflow_local/main.zig",
                here.parents[2] / "src/gpu/zml/sdk/trace.zig"):
        dst = destination / src.name
        if not dst.exists() or digest(dst) != digest(src):
            shutil.copyfile(src, dst)
    command = [args.bazel, *args.bazel_startup_arg]
    if args.bazel_root:
        command += ["--output_user_root=" + str(args.bazel_root.resolve())]
    command += ["build", "--config=release", *args.bazel_arg, "//kirari_match_local_bench:rayon4"]
    with (args.sortie / "compilation.log").open("w") as stream:
        subprocess.run(command, cwd=args.sdk, check=True, stdout=stream, stderr=subprocess.STDOUT)
    return args.sdk / "bazel-bin/kirari_match_local_bench/rayon4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("paire", "captures", "sortie", "plugin", "banc"):
        parser.add_argument("--" + key, required=True, type=lambda s: Path(s).resolve())
    emitter = parser.add_mutually_exclusive_group(required=True)
    emitter.add_argument("--emetteur", type=lambda s: Path(s).resolve())
    emitter.add_argument("--sdk", type=lambda s: Path(s).resolve())
    parser.add_argument("--bazel", default="bazel")
    parser.add_argument("--bazel-root", type=Path)
    parser.add_argument("--bazel-startup-arg", action="append", default=[])
    parser.add_argument("--bazel-arg", action="append", default=[])
    parser.add_argument("--hauteur", type=int, choices=[72, 144], default=72)
    parser.add_argument("--passes", type=int, default=80)
    parser.add_argument("--chauffe", type=int, default=12)
    args = parser.parse_args()
    require(args.passes >= 2 and args.chauffe > 0, "il faut au moins deux mesures et un préchauffage")
    if args.sdk:
        executable = shutil.which(args.bazel)
        if not executable:
            parser.error(f"Bazel introuvable : {args.bazel}")
        args.bazel = str(Path(executable).resolve())
    h, w = args.hauteur, {72: 120, 144: 240}[args.hauteur]
    args.sortie.mkdir(parents=True, exist_ok=False)
    feeds = read_features(args.captures, h, w)
    ref = extract(args.paire, feeds, args.sortie)
    args.frontal = args.emetteur or build(args)
    subprocess.run([args.frontal, str(h), str(w), args.sortie], check=True)
    spec = {"variants": ["direct", "tuiles"], "output": list(ref.shape), "inputs": [],
            "source": str(args.paire), "source_sha256": digest(args.paire),
            "subgraph_sha256": digest(args.sortie / "local.onnx"), "captures": str(args.captures),
            "precision": "entrées et sortie FP16, calcul élargi FP32 de la paire ZML ; Cast_60 FP16 avant le flot initial",
            "logical_macs": {"direct": 2*h*w*81*128, "tuiles": 2*h*w*160*128},
            "input_output_min_bytes_fp16": (2*128*2 + 2*2)*h*w*2 + 2*2*h*w*2}
    for (name, a), filename in zip(feeds.items(), ("q.fp16", "k.fp16", "initial.fp16"), strict=True):
        path = args.sortie / filename
        a.tofile(path)
        spec["inputs"].append({"file": filename, "shape": list(a.shape), "onnx": name, "sha256": digest(path)})
    (args.sortie / "case.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")
    measure(args, spec, args.banc)
    out = args.sortie / "rapport.json"
    d = json.loads(out.read_text())
    d["vs_onnx_fp16"] = {name: flow_errors(np.fromfile(args.sortie / f"{name}.fp16", "<f2").reshape(ref.shape), ref)
                         for name in spec["variants"]}
    out.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(d["vs_onnx_fp16"], ensure_ascii=False))


if __name__ == "__main__":
    with essai_exclusif():
        main()
