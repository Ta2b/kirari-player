#!/usr/bin/env python3
"""Chronomètre les huit résiduels du bloc 2 de DistilDRBA sur la forme du panoramique."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

import couche_span
import origine
from serie import essai_exclusif
from span_layer.memory import inspect_memory


HERE = Path(__file__).resolve().parent
SHAPE = (1, 96, 48, 80)
VARIANTS = ["direct", "vertical_dot"]
FIRST = "/block2/conv0/conv0.1/conv0.1.1/LeakyRelu_output_0"
LAST = "/block2/convblock/convblock.7/relu/LeakyRelu_output_0"


def build(args):
    dest = args.sdk / "kirari_drba_body_bench"
    dest.mkdir(exist_ok=True)
    files = [HERE / "distil_corps" / n for n in ("main.zig", "BUILD.bazel")]
    files += [HERE.parents[2] / "src/gpu/zml/sdk" / n
              for n in ("trace.zig", "rife_blocks.zig", "rife_activation.zig", "motion_conv.zig")]
    for source in files:
        target = dest / source.name
        if not target.is_file() or couche_span.digest(source) != couche_span.digest(target):
            shutil.copyfile(source, target)
    args_bazel = [args.bazel, *args.bazel_startup_arg]
    if args.bazel_root:
        args_bazel.append("--output_user_root=" + str(args.bazel_root))
    with (args.sortie / "compilation-corps.log").open("w") as log:
        subprocess.run([*args_bazel, "build", "--config=release", *args.bazel_arg, "//kirari_drba_body_bench:distil_corps"],
                       check=True, cwd=args.sdk, stdout=log, stderr=subprocess.STDOUT)
    return args.sdk / "bazel-bin/kirari_drba_body_bench/distil_corps"


def prepare(args):
    model = onnx.load(args.modele)
    inputs = list(model.graph.input)
    if [v.name for v in inputs] != ["pair01", "pair12"]:
        raise ValueError("deux entrées DistilDRBA attendues")
    for v in inputs:
        t = v.type.tensor_type
        if t.elem_type != onnx.TensorProto.FLOAT16 or len(t.shape.dim) != 4:
            raise ValueError("entrée NCHW FP16 attendue")
        for dim, n in zip(t.shape.dim, (1, 7, 768, 1280), strict=True):
            if dim.HasField("dim_value") and dim.dim_value != n:
                raise ValueError("modèle incompatible avec la géométrie de lecture")
            dim.dim_value = n
    model = onnx.shape_inference.infer_shapes(model)
    shapes = {v.name: v.type.tensor_type for v in model.graph.value_info}
    for n in (FIRST, LAST):
        t = shapes[n]
        if t.elem_type != onnx.TensorProto.FLOAT16:
            raise ValueError("activation DistilDRBA FP16 attendue")
        t.ClearField("shape")
        for size in SHAPE:
            t.shape.dim.add().dim_value = size
    extractor = onnx.utils.Extractor(model)
    body = extractor.extract_model([FIRST], [LAST])
    tensors = {t.name: numpy_helper.to_array(t) for t in body.graph.initializer}
    chain = list(body.graph.node)
    if len(chain) != 32:
        raise ValueError("huit résiduels ONNX attendus")
    current = FIRST
    with (args.sortie / "poids.fp16").open("wb") as stream:
        for i in range(8):
            conv, mul, add, act = chain[4*i:4*i+4]
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in conv.attribute}
            alpha = next((a.f for a in act.attribute if a.name == "alpha"), 0.01)
            if ([n.op_type for n in (conv, mul, add, act)] != ["Conv", "Mul", "Add", "LeakyRelu"]
                    or conv.input[0] != current or mul.input[0] != conv.output[0]
                    or set(add.input) != {mul.output[0], current} or act.input[0] != add.output[0]
                    or abs(alpha - 0.2) > 1e-6 or attrs.get("pads") != [1, 1, 1, 1]
                    or attrs.get("strides", [1, 1]) != [1, 1] or attrs.get("dilations", [1, 1]) != [1, 1]
                    or attrs.get("group", 1) != 1):
                raise ValueError(f"résiduel ONNX inattendu à la couche {i}")
            for name, dims in zip([*conv.input[1:], mul.input[1]], ((96, 96, 3, 3), (96,), (1, 96, 1, 1)), strict=True):
                t = tensors[name]
                if t.dtype != np.float16 or t.shape != dims or not np.isfinite(t).all():
                    raise ValueError(f"poids atypiques : {name}")
                stream.write(t.astype("<f2", copy=False).tobytes())
            current = act.output[0]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1

    def run(sub, data):
        session = ort.InferenceSession(sub.SerializeToString(), opts, providers=["CPUExecutionProvider"])
        return session.run(None, data)[0]

    if args.activation:
        first = np.fromfile(args.activation, "<f2").reshape(SHAPE)
    else:
        # Mire vidéo commune aux variantes. FFmpeg convertit trois vraies images
        # en RGB et le préfixe ONNX les transforme en activations intermédiaires.
        cmd = ["ffmpeg", "-v", "error", "-ss", "2", "-i", str(args.video), "-an", "-frames:v", "3",
               "-vf", "scale=1280:720:flags=bilinear,pad=1280:768:0:24", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
        frames = np.frombuffer(subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout, np.uint8)
        frames = (frames.reshape(3, 768, 1280, 3).transpose(0, 3, 1, 2).astype(np.float32) / 255).astype(np.float16)
        instant = np.full((1, 768, 1280), 0.5, np.float16)
        feeds = {v.name: np.concatenate([frames[i], frames[i+1], instant])[None, ...] for i, v in enumerate(inputs)}
        first = run(extractor.extract_model(list(feeds), [FIRST]), feeds)
    if first.shape != SHAPE or not np.isfinite(first).all() or not np.any(first):
        raise ValueError("activation d'entrée incorrecte")
    first.astype("<f2", copy=False).tofile(args.sortie / "entree.fp16")
    return run(body, {FIRST: first})


def errors(x, y):
    delta = x.astype(np.float64) - y.astype(np.float64)
    if x.shape != SHAPE or y.shape != SHAPE or not np.isfinite(delta).all():
        raise ValueError("sortie non finie ou forme incorrecte")
    reference = np.linalg.norm(y.astype(np.float64))
    if not reference:
        raise ValueError("sortie de référence nulle")
    return {"rms": float(np.sqrt(np.mean(delta**2))), "max": float(np.abs(delta).max()),
            "relative_l2": float(np.linalg.norm(delta) / reference)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s: Path(s).absolute()
    for arg in ("modele", "plugin", "sortie"):
        p.add_argument("--" + arg, required=True, type=path)
    p.add_argument("--mesureur", type=path, help="span_layer déjà compilé avec la commande measure-fragment")
    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument("--activation", type=path, help="NCHW FP16 brut issu de la deuxième descente du bloc 2")
    inp.add_argument("--video", type=path, help="extraire l'activation d'un trio vidéo à 2 s avec ONNX Runtime CPU")
    front = p.add_mutually_exclusive_group(required=True)
    front.add_argument("--sdk", type=path)
    front.add_argument("--emetteur", type=path)
    p.add_argument("--bazel", default="bazel")
    p.add_argument("--bazel-root", type=path)
    p.add_argument("--bazel-startup-arg", action="append", default=[])
    p.add_argument("--bazel-arg", action="append", default=[])
    p.add_argument("--chauffe", type=int, default=15)
    p.add_argument("--passes", type=int, default=100)
    a = p.parse_args()
    if a.chauffe < 1 or a.passes < 2:
        p.error("--chauffe >= 1 et --passes >= 2 sont requis")
    if not a.sdk and not a.mesureur:
        p.error("--mesureur requis avec --emetteur")
    if a.sdk:
        binary = shutil.which(a.bazel)
        if not binary:
            p.error("Bazel introuvable")
        a.bazel = str(Path(binary).absolute())
    d = a.sortie
    d.mkdir(parents=True, exist_ok=False)
    expected = prepare(a)
    emitter = a.emetteur or build(a)
    runner = a.mesureur or couche_span.build(a, HERE)
    with (d / "tracage.log").open("w") as log:
        subprocess.run([emitter, d / "poids.fp16", d], stdout=log, stderr=subprocess.STDOUT, check=True)
    spec = {"variants": VARIANTS, "inputs": [{"shape": SHAPE, "file": "entree.fp16"}], "output": SHAPE}
    (d / "case.json").write_text(json.dumps(spec))
    env = couche_span.cuda_environment(a.plugin)
    with (d / "pjrt.tsv").open("w") as log:
        subprocess.run([runner, "measure-fragment", a.plugin, d, str(a.passes), str(a.chauffe)], env=env,
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    report = {"case": spec, "XLA_FLAGS": env.get("XLA_FLAGS"), "warmup_per_round": a.chauffe, "rounds": [],
              "memory_bytes": {}, "hlo": {}, "allocations": {},
              "sha256": {str(f): origine.digest(f) for f in (a.modele, a.activation or a.video, d / "entree.fp16",
                                                             d / "poids.fp16", emitter, runner, a.plugin)}}
    couche_span.records(a, (d / "pjrt.tsv").read_text(errors="replace"), report, VARIANTS)
    values = {}
    for name in VARIANTS:
        [cache] = d.glob(name + ".mlir.*.0.pjrt")
        audit = origine.audit(d / (name + ".mlir"), cache, d)
        op = "convolution" if name == "direct" else "dot_general"
        if audit["stablehlo_custom_calls"] or audit["stablehlo_ops"].get(op) != 8:
            raise ValueError(f"les huit opérations attendues du corps sont absentes de {name}")
        report["hlo"][name] = audit
        report["allocations"][name] = inspect_memory(cache)
        values[name] = np.fromfile(d / (name + ".fp16"), "<f2").reshape(SHAPE)
    report["errors"] = {"vertical_vs_direct": errors(values["vertical_dot"], values["direct"]),
                        **{name + "_vs_onnx": errors(v, expected) for name, v in values.items()}}
    report["quality_pass"] = all(e["relative_l2"] <= 0.01 for e in report["errors"].values())
    (d / "rapport.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(d / "rapport.json")
    if not report["quality_pass"]:
        raise SystemExit("écart relatif du corps supérieur à 1 %")


if __name__ == "__main__":
    with essai_exclusif():
        main()
