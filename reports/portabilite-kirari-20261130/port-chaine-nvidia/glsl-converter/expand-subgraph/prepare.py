#!/usr/bin/env python3
"""Prépare un extrait exact de TemporalFix S1 et son programme Vulkan, sans ouvrir de GPU."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import struct
import subprocess

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RELEASE = ROOT / "build/chantier-nvidia/release-nvidia"
NODES = ("/aligner/Unsqueeze_96", "/aligner/Expand_3", "/aligner/Reshape_18", "/aligner/Concat_57")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def prepare_fixture(source, out):
    model = onnx.load(source)
    nodes = {node.name: node for node in model.graph.node}
    selected = [nodes[name] for name in NODES]
    unsqueeze, expand, reshape, concat = selected
    boundary = [unsqueeze.input[0], *list(concat.input)[1:]]
    controls = [unsqueeze.input[1], expand.input[1], reshape.input[1]]
    output = concat.output[0]
    wanted = [*boundary, *controls, output]
    annotated = onnx.shape_inference.infer_shapes(model, check_type=True).graph
    info = {value.name: value for value in [*annotated.input, *annotated.output, *annotated.value_info]}
    for name in wanted:
        value = info.get(name, helper.make_tensor_value_info(name, onnx.TensorProto.INT64, [None]))
        model.graph.output.append(value)
    original = session(model)
    port, = original.get_inputs()
    camera = np.random.default_rng(746).random(port.shape, dtype=np.float32).astype(np.float16)
    data = dict(zip(wanted, original.run(wanted, {port.name: camera}), strict=True))
    if any(data[name].dtype != np.dtype("<f2") for name in [*boundary, output]):
        raise ValueError("Frontière TemporalFix FP16 attendue")
    fixed_inputs = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT16, data[name].shape)
                    for name in boundary]
    fixed_output = helper.make_tensor_value_info(output, onnx.TensorProto.FLOAT16, data[output].shape)
    extracted = helper.make_graph(selected, "TemporalFix-S1-Expand-3", fixed_inputs, [fixed_output],
                                  [numpy_helper.from_array(data[name], name) for name in controls])
    model.graph.CopyFrom(extracted)
    onnx.checker.check_model(model, full_check=True)
    if [node.SerializeToString() for node in model.graph.node] != [node.SerializeToString() for node in selected]:
        raise ValueError("Nœud TemporalFix réécrit")
    witness, = session(model).run([output], {name: data[name] for name in boundary})
    if witness.tobytes() != data[output].tobytes():
        raise ValueError("La frontière extraite diverge du modèle complet")
    onnx.save(model, out / "subgraph.onnx")
    for k, name in enumerate(boundary):
        (out / f"input-{k}.f16").write_bytes(data[name].tobytes())
    (out / "output.f16").write_bytes(witness.tobytes())
    return dict(model_sha256=sha(source), nodes=list(NODES), input_shapes=[list(data[name].shape) for name in boundary],
                output_shape=list(witness.shape), different_outputs=0, elements=witness.size,
                control_values={name: data[name].tolist() for name in controls}, ort=ort.__version__)


def compile_runner(out, gather=False, concat_project=False):
    lower = ROOT / "src/gpu/vulkan/backend/net_lower.cpp"
    source = lower.read_text()
    anchor = "  if (unary_kernel(n.op)) return unary(index);\n  switch (n.op) {\n"
    if source.count(anchor) != 1:
        raise ValueError("Point d’abaissement Vulkan absent ou ambigu")
    patched = out / "net_lower.cpp"
    branches = (HERE / "expand_lower.inc").read_text()
    extra = []
    if gather:
        branches += (HERE / "gather_lower.inc").read_text()
        header = '#include "' + str(HERE / "gather_plan.inc") + '"\n\n'
        before = "namespace kirari::gpu::vk::net {"
        source = source.replace(before, header + before, 1)
        for name, old, updated in (
            ("net_alias", "        case ir::OpKind::Slice:\n", """        case ir::OpKind::Gather:
          gather(node);
          break;
"""),
            ("net_lower_conv", "    case ir::OpKind::Shape:\n    case ir::OpKind::Gather:\n", """    case ir::OpKind::Gather:
      if (auto segments = private_gather::plan(graph, node); !segments) return std::unexpected(segments.error());
      return std::vector<KernelChoice>{{.variant = "default"}};
    case ir::OpKind::Shape:
"""),
        ):
            original = ROOT / "src/gpu/vulkan/backend" / f"{name}.cpp"
            text = original.read_text()
            if text.count(old) != 1:
                raise ValueError(f"Point Gather absent ou ambigu dans {name}")
            replacement = updated + old if name == "net_alias" else updated
            text = text.replace(old, replacement).replace(before, header + before, 1)
            if name == "net_alias":
                position = "  void slice(const ir::Node& node) {"
                text = text.replace(position, """  void gather(const ir::Node& node) {
    const auto segments = private_gather::plan(graph_, node);
    if (!segments || segments->size() != 1) return;
    const auto in = node.inputs[0];
    const auto& source = graph_.tensors[in];
    const auto offset = static_cast<std::uint64_t>(segments->front().source) * ir::element_size(source.type);
    const bool external = graph_.tensors[root(in)].kind == ir::TensorKind::Input;
    view(node.outputs[0], in, offset, external);
  }

""" + position)
            destination = out / original.name
            destination.write_text(text)
            extra.append(destination)
    patched.write_text(source.replace(anchor, anchor + branches))
    target = "src/gpu/vulkan/backend/CMakeFiles/kirari_vk_backend.dir/net_lower.cpp.o"
    get_commands = ["ninja", "-C", str(RELEASE), "-t", "commands"]
    compiles = subprocess.check_output([*get_commands, target], text=True, timeout=15).splitlines()
    cxx = shlex.split(compiles[-1])
    if cxx[-2:] != ["-c", str(lower)]:
        raise ValueError("Commande Release de net_lower inattendue")
    cxx = cxx[:cxx.index("-MD")]
    target = "kirari_onnx_info"
    commands = subprocess.check_output([*get_commands, target], text=True, timeout=15).splitlines()
    link = shlex.split(commands[-1])
    first = next(i for i, arg in enumerate(link) if arg.endswith("/onnx_info_main.cpp.o"))
    first_lib = next(i for i, arg in enumerate(link) if arg.endswith("/libkirari_vk_backend.a"))
    flags = [arg for arg in link[2:first] if not arg.startswith("-Wl,--dependency-file=")]
    sources = [patched, HERE / "runner.cpp", *extra]
    objects = [out / f"{source.stem}.o" for source in sources]
    args = [[*cxx, *(["-DKIRARI_CONCAT_PROJECT"] if concat_project and source.stem == "runner" else []),
             "-c", str(source), "-o", str(obj)] for source, obj in zip(sources, objects, strict=True)]
    args.append([*flags, *map(str, objects), "-o", str(out / "runner"), *link[first_lib:-2]])
    with (out / "build.log").open("w") as log:
        for command in args:
            subprocess.run(command, cwd=RELEASE, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=45)
    return args


def verify_program(out, contract, source):
    runner = out / "runner"
    lowered = subprocess.check_output([runner, "--inspect", out / "subgraph.onnx"], text=True, timeout=15)
    (out / "program.log").write_text(lowered)
    expand = next(row for row in json.loads(contract.read_text())["dispatches"] if row["node"] == NODES[1])
    dispatches = [line.split() for line in lowered.splitlines() if line.startswith("dispatch ")]
    first = dispatches.pop(0)
    if (first[1:3], list(map(int, first[3:6])), struct.pack("<11I", *map(int, first[6:])).hex()) != (
            [NODES[1], "net_expand_f16"], expand["grid"], expand["push_le"]):
        raise ValueError("Push émis par Lowerer différent du contrat ORT")
    if len(dispatches) != 5 or any(row[1:3] != [NODES[3], "net_copy_f16"] for row in dispatches):
        raise ValueError("Dispatchs du Concat natif ou vues contiguës inattendus")
    for node, parent in ((NODES[0], "/aligner/Resize"), (NODES[2], NODES[1])):
        if f"alias {node}_output_0 {parent}_output_0 0" not in lowered:
            raise ValueError(f"Vue zéro copie absente pour {node}")
    blockers = subprocess.check_output([runner, "--full-blocker", source], text=True, timeout=30)
    (out / "full-blocker.log").write_text(blockers)
    return dict(expand_push_exact=True, runtime_dispatches=1 + len(dispatches), current_full_blocker=blockers.splitlines())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    fixture = prepare_fixture(args.model, out)
    commands = compile_runner(out)
    proof = verify_program(out, args.contract, args.model)
    receipt = dict(fixture=fixture, proof=proof, gpu_accessed=False, commands=commands,
                   artifacts={p.name: sha(p) for p in (out / "subgraph.onnx", out / "runner", out / "output.f16")})
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"fixture": fixture, "proof": proof}))


if __name__ == "__main__":
    main()
