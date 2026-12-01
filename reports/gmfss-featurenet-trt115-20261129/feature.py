#!/usr/bin/env python3
"""Préflight/qualification d'un FeatureNet GMFSS par image, sans modifier le lecteur.

Toutes les opérations ici sont CPU. trtexec et l'éventuel témoin CUDA sont externes.
La référence FP32 est la coupe non réécrite du poids de production, pas le candidat.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/bench/qualite"))
from fp32 import promote

SOURCE_SHA = "3a97c5c7739732c7aff4d5813a15cb9d2c75fe49079865d9df88134330cbf479"
SOURCE = Path.home() / ".cache/kirari/modeles/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62.onnx"
INPUT = "image"
OUTPUTS = ("feature0_1", "source0_2", "source0_3")
SHAPE = (1, 3, 1152, 1920)
SHAPES = ((1, 64, 576, 960), (1, 128, 288, 480), (1, 192, 144, 240))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def cut(source):
    require(sha(source) == SOURCE_SHA, "poids paire différent du manifeste")
    original = onnx.load(source)
    producers = {v: n for n in original.graph.node for v in n.output}
    initializers = {t.name: t for t in original.graph.initializer}
    boundary = "/Slice_output_0"
    needed, selected = set(OUTPUTS), set()
    while needed:
        edge = needed.pop()
        if edge in initializers or edge == boundary:
            continue
        node = producers[edge]
        require(node.name.startswith("/feat_ext/"), f"opérateur hors FeatureNet: {node.name}")
        if node.name not in selected:
            selected.add(node.name)
            needed.update(node.input)
    nodes = [copy.deepcopy(n) for n in original.graph.node if n.name in selected]
    for n in nodes:
        n.input[:] = [INPUT if x == boundary else x for x in n.input]
    used = {x for n in nodes for x in n.input}
    weights = [copy.deepcopy(t) for t in original.graph.initializer if t.name in used]
    require(len(nodes) == 36 and len(weights) == 18 and sum(n.op_type == "Conv" for n in nodes) == 6,
            "topologie/poids inattendus")
    graph = helper.make_graph(nodes, "GMFSS FeatureNet exact", [helper.make_tensor_value_info(INPUT, TensorProto.FLOAT16, SHAPE)],
                              [helper.make_tensor_value_info(n, TensorProto.FLOAT16, s) for n, s in zip(OUTPUTS, SHAPES)], weights)
    model = helper.make_model(graph, opset_imports=original.opset_import, ir_version=original.ir_version)
    onnx.checker.check_model(model, full_check=True)
    return model


def rewrite(exact):
    model = copy.deepcopy(exact)
    nodes = list(model.graph.node)
    replaced = []
    for i in range(0, 36, 6):
        relu, neg, reluneg, mul, sub, conv = nodes[i:i+6]
        require([n.op_type for n in nodes[i:i+6]] == ["Relu", "Neg", "Relu", "Mul", "Sub", "Conv"], "motif PReLU inattendu")
        x = relu.input[0]
        require(list(neg.input) == [x] and list(reluneg.input) == list(neg.output) and
                mul.input[1] == reluneg.output[0] and list(sub.input) == [relu.output[0], mul.output[0]] and
                conv.input[0] == sub.output[0], "ordre arithmétique différent")
        slope = next(t for t in model.graph.initializer if t.name == mul.input[0])
        require(list(slope.dims) == [1, 1, 1, 1] and slope.data_type == TensorProto.FLOAT16, "pente non scalaire")
        replaced.extend([helper.make_node("PRelu", [x, slope.name], list(sub.output), name=sub.name + "/PRelu"), copy.deepcopy(conv)])
    del model.graph.node[:]
    model.graph.node.extend(replaced)
    model.graph.name = "GMFSS FeatureNet PRelu static CHW"
    onnx.checker.check_model(model, full_check=True)
    return model


def smaller(model, h, w):
    m = copy.deepcopy(model)
    shape = (1, 3, h, w)
    for v, dims in [(m.graph.input[0], shape)] + [(v, (1, c, (h + 2**(i+1)-1)//2**(i+1), (w + 2**(i+1)-1)//2**(i+1))) for i, (v,c) in enumerate(zip(m.graph.output, (64,128,192)))]:
        for d, size in zip(v.type.tensor_type.shape.dim, dims):
            d.dim_value = size
    onnx.checker.check_model(m, full_check=True)
    return m


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(promote(model).SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])
    require(s.get_providers() == ["CPUExecutionProvider"], "oracle non CPU")
    return s


def derive(args):
    exact = cut(args.source)
    candidate = rewrite(exact)
    # Test sur deux géométries modestes, dimensions impaires, négatifs et bords inclus.
    rng = np.random.default_rng(29011)
    controls = []
    for h,w in [(17,23), (32,48)]:
        x = rng.uniform(-1,1,(1,3,h,w)).astype(np.float16).astype(np.float32)
        a = session(smaller(exact,h,w)).run(None, {INPUT:x})
        b = session(smaller(candidate,h,w)).run(None, {INPUT:x})
        diffs = [float(np.max(np.abs(y-z))) for y,z in zip(a,b)]
        require(all(np.array_equal(y,z) for y,z in zip(a,b)), f"réécriture non exacte CPU FP32: {diffs}")
        controls.append({"shape":list(x.shape), "max_abs":diffs})
    args.out.mkdir(parents=True, exist_ok=False)
    paths = [args.out / "feature-exact.onnx", args.out / "feature-prelu.onnx"]
    for m,p in zip((exact,candidate),paths):
        onnx.save(m,p)
    receipt = {"source":str(args.source), "source_sha256":SOURCE_SHA, "models":{p.name:sha(p) for p in paths},
               "nodes":[36,12], "oracle_cpu_controls":controls, "input":list(SHAPE), "outputs":dict(zip(OUTPUTS,SHAPES)),
               "onnx":onnx.__version__, "ort":ort.__version__}
    (args.out / "derive.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))


def make_case(args):
    if args.real:
        x = np.fromfile(args.real,dtype="<f2")
        require(x.size == 3*1080*1920, "entrée réelle RGB planaire 1080p requise")
        x = np.pad(x.reshape(1,3,1080,1920),((0,0),(0,0),(36,36),(0,0)),mode="edge")
    else:
        # Image synthétique déterministe : aplats, traits fins, damier, bords et rampes.
        y,xg = np.ogrid[:1152,:1920]
        edge = np.where((xg%173)<2,0.02,np.where((xg//37+y//29)%2,0.95,0.28))
        edge = np.broadcast_to(edge, (1152,1920))
        x = np.stack([edge, np.broadcast_to(xg/1919,(1152,1920)),np.broadcast_to(y/1151,(1152,1920))])[None].astype("<f2")
    require(x.shape == SHAPE and np.isfinite(x).all(), "forme/valeurs d'entrée")
    require(not args.out.exists(), "fichier entrée existe")
    np.ascontiguousarray(x, dtype="<f2").tofile(args.out)
    print(json.dumps({"shape":list(SHAPE),"sha256":sha(args.out),"real":str(args.real) if args.real else None}))


def metrics(got, reference):
    require(got.shape == reference.shape and np.isfinite(got).all() and np.isfinite(reference).all(), "sortie non finie/forme")
    # Une sortie (et chaque canal) a sa propre crête, au moins 1 : mêmes unités que la garde produit.
    ref = reference[0]
    err = np.abs(got[0].astype(np.float32)-ref)
    mse = np.mean(np.square(err,dtype=np.float64),axis=(1,2))
    peak = np.maximum(1,np.max(np.abs(ref),axis=(1,2)))
    db = -10*np.log10(np.maximum(mse,1e-30)/np.square(peak,dtype=np.float64))
    db_all = float(-10*np.log10(max(float(np.mean(mse)),1e-30)/float(np.max(peak))**2))
    return {"psnr":db_all,"min_channel_db":float(np.min(db)),"channel_db":db.tolist(),
            "max_abs":float(np.max(err)),"p99_abs":float(np.quantile(err,0.99)),"sha256":digest(got)}


def load_raw(folder,name,shape):
    # Le nom exact du dump trtexec doit être unique. Le runner natif utilise name.f16.
    direct = folder / (name+".f16")
    files = [direct] if direct.is_file() else list(folder.glob(f"*.output.{name}.raw"))
    if not files:
        files = [p for p in folder.glob("*.output.*.raw") if name in p.name]
    require(len(files)==1 and files[0].stat().st_size==int(np.prod(shape))*2, f"dump absent/ambigu/format: {name}")
    return np.memmap(files[0],dtype="<f2",mode="r",shape=shape)


def compare(args):
    x = np.fromfile(args.input,dtype="<f2").reshape(SHAPE)
    model = onnx.load(args.model)
    require(len(model.graph.node)==36,"oracle doit rester la coupe non réécrite")
    actual_input = list(args.candidate.glob("*.input.*.raw"))
    if actual_input:
        require(len(actual_input)==1 and sha(actual_input[0])==sha(args.input),"entrée physique différente")
    oracle = session(model).run(list(OUTPUTS),{INPUT:x.astype(np.float32)})
    rows = {}
    good = True
    for name,shape,ref in zip(OUTPUTS,SHAPES,oracle):
        m = metrics(load_raw(args.candidate,name,shape),ref)
        gate = m["psnr"]>=65 and m["min_channel_db"]>=50
        row = {"oracle_sha256":digest(ref), "candidate":m, "absolute_gate":bool(gate)}
        if args.native:
            native = metrics(load_raw(args.native,name,shape),ref)
            relative = (native["psnr"]>=65 and native["min_channel_db"]>=50 and
                        m["psnr"]>=native["psnr"]-0.5 and m["min_channel_db"]>=native["min_channel_db"]-0.5 and
                        m["max_abs"]<=max(0.002,native["max_abs"]*1.10) and
                        m["p99_abs"]<=max(0.0002,native["p99_abs"]*1.10))
            row.update(native=native,relative_gate=bool(relative))
            gate &= relative
        rows[name] = row
        good &= gate
    report = {"input_sha256":sha(args.input),"model_sha256":sha(args.model), "outputs":rows,"passed":bool(good)}
    require(not args.out.exists(), "rapport existe")
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"passed":bool(good),"summary":{k:{l:v[l]["psnr"] for l in ("candidate","native") if l in v} for k,v in rows.items()}},indent=2))
    return 0 if good else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd",required=True)
    d = sub.add_parser("derive"); d.add_argument("out",type=Path); d.add_argument("--source",type=Path,default=SOURCE); d.set_defaults(run=derive)
    c = sub.add_parser("case"); c.add_argument("out",type=Path); c.add_argument("--real",type=Path); c.set_defaults(run=make_case)
    q = sub.add_parser("compare"); q.add_argument("--model",required=True,type=Path); q.add_argument("--input",required=True,type=Path); q.add_argument("--candidate",required=True,type=Path); q.add_argument("--native",type=Path); q.add_argument("--out",required=True,type=Path); q.set_defaults(run=compare)
    args=p.parse_args(); return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
