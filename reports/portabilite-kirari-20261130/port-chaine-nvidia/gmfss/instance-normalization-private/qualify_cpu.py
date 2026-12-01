#!/usr/bin/env python3
"""Inventorie les nœuds InstanceNormalization et vérifie leur référence GLSL sur CPU."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import onnx

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(PROJECT))
from inventory import specialize, tensor

LOCAL = 128
EPSILON = np.float32(1e-5)
IEEE_HALF = onnx.TensorProto.FLOAT16


def require(condition, what):
    if not condition:
        raise ValueError(what)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compile_glsl():
    src = HERE / "instance_normalization.comp"
    spv = HERE / "instance_normalization.spv"
    command = ["glslangValidator", "-V", "--target-env", "vulkan1.3", "-S", "comp", "-o", str(spv), str(src)]
    validation = ["spirv-val", "--target-env", "vulkan1.3", str(spv)]
    for name, run in (("compile.log", command), ("validate.log", validation)):
        with (HERE / name).open("w") as stream:
            subprocess.run(run, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=30)
    text = subprocess.check_output(["spirv-dis", spv], text=True, timeout=15)
    (HERE / "instance_normalization.spvasm").write_text(text)
    names = ("source", "scale", "bias", "destination")
    found = {name: int(binding) for name, binding in re.findall(r"OpDecorate %(\w+) Binding (\d+)", text)}
    require(found == dict(zip(names, range(4), strict=True)) and all(f"OpDecorate %{n} DescriptorSet 0" in text for n in names)
            and all(f"OpDecorate %{n} NonWritable" in text for n in names[:3])
            and "OpDecorate %destination NonReadable" in text, "ABI ensemble 0")
    require("OpEntryPoint GLCompute %main \"main\"" in text and f"LocalSize {LOCAL} 1 1" in text
            and all(f"OpMemberDecorate %Params {i} Offset {i * 4}" in text for i in range(3))
            and "OpVariable %_ptr_PushConstant_Params PushConstant" in text, "ABI lancement/push")
    require("OpCapability StorageBuffer16BitAccess" in text and "OpCapability Float16" not in text
            and "OpTypeFloat 16" in text and "OpFConvert %half" in text
            and "OpTypeArray %float %uint_128" in text and "InverseSqrt" in text
            and "NoContraction" in text and text.count("OpControlBarrier %uint_2 %uint_2 %uint_264") == 3,
            "stockage, calcul ou barrières SPIR-V")
    return {"source_sha256": digest(src), "spirv_sha256": digest(spv),
            "compiler": subprocess.check_output(["glslangValidator", "--version"], text=True).splitlines()[0],
            "commands": [command, validation], "local_size": [LOCAL, 1, 1],
            "descriptor_set": 0, "bindings": found, "parameter_bytes": 12,
            "workgroup_shared_bytes": 4 * LOCAL, "precision": "FP16 storage, FP32 math"}


def constants(graph, graph_producers, name):
    weights = {item.name: item for item in graph.initializer}
    if name in weights:
        value = weights[name]
    else:
        producer = graph_producers[name]
        require(producer.op_type == "Constant", f"paramètre FP16 constant attendu {name}")
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in producer.attribute}
        require(set(attrs) == {"value"}, f"forme de constante {name}")
        value = attrs["value"]
    require(value.data_type == IEEE_HALF, f"paramètre FP16 {name}")
    return onnx.numpy_helper.to_array(value)


def inventory():
    manifest = json.loads((PROJECT / "convolutions.json").read_text())
    output, shapes = {}, set()
    for model_key in ("pair_full", "pair_half"):
        spec = manifest["graphs"][model_key]
        path = ROOT / spec["path"]
        require(digest(path) == spec["sha256"], f"empreinte {model_key}")
        model = onnx.load(path)
        specialize(model.graph, *manifest["work_size"])
        inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
        graph = inferred.graph
        types = {v.name: tensor(v) for v in (*graph.input, *graph.output, *graph.value_info)}
        producers = {v: node for node in graph.node for v in node.output}
        reachable, pending = set(), [v.name for v in graph.output]
        while pending:
            value = pending.pop()
            node = producers.get(value)
            if value in reachable:
                continue
            reachable.add(value)
            if node is not None:
                pending.extend(node.input)
        result = []
        for node in graph.node:
            if node.op_type != "InstanceNormalization":
                continue
            require(node.output[0] in reachable and len(node.input) == 3 and len(node.output) == 1, node.name)
            source, out = types[node.input[0]], types[node.output[0]]
            scale, bias = (constants(graph, producers, name) for name in node.input[1:])
            shape = tuple(source["shape"])
            attr = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            require(source == out and source["dtype"] == "FLOAT16" and len(shape) == 4 and shape[0] == 2
                    and shape[1] in (64, 96, 128) and all(v > 0 for v in shape)
                    and scale.shape == bias.shape == (shape[1],) and np.isfinite(scale).all() and np.isfinite(bias).all()
                    and attr.keys() <= {"epsilon"} and np.float32(attr.get("epsilon", EPSILON)) == EPSILON, node.name)
            shapes.add(shape)
            result.append({"node": node.name, "x": node.input[0], "scale": node.input[1], "bias": node.input[2],
                           "y": node.output[0], "shape": shape, "epsilon_f32": float(EPSILON),
                           "push": [shape[1], shape[2] * shape[3], float(EPSILON)], "groups": [shape[1], 2, 1],
                           "scale_sha256": hashlib.sha256(scale.tobytes()).hexdigest(),
                           "bias_sha256": hashlib.sha256(bias.tobytes()).hexdigest(),
                           "scale_all_one": bool(np.all(scale == 1)), "bias_all_zero": bool(np.all(bias == 0))})
        require(len(result) == 15, f"quinze nœuds atteignables {model_key}")
        output[model_key] = {"model_sha256": spec["sha256"], "opsets": spec["opsets"], "nodes": result}
    require(len(shapes) == 6, "six signatures exactes")
    return output, sorted(shapes)


def sum_shader(values):
    partial = np.zeros(LOCAL, dtype=np.float32)
    for begin in range(0, len(values), LOCAL):
        block = values[begin:begin + LOCAL]
        partial[:len(block)] += block
    for step in (64, 32, 16, 8, 4, 2, 1):
        partial[:step] += partial[step:2 * step]
    return partial[0]


def compute_shader(x, scale, bias):
    centered = x.astype(np.float32) - np.float32(x[0])
    count = np.float32(x.size)
    mean = sum_shader(centered) / count
    delta = centered - mean
    variance = sum_shader(delta * delta) / count
    inv = np.float32(1) / np.sqrt(variance + EPSILON)
    result = ((delta * inv) * np.float32(scale) + np.float32(bias)).astype(np.float16)
    return result, float(variance)


def oracle(x, scale, bias):
    widened = x.astype(np.float64)
    mean = widened.mean()
    delta = widened - mean
    variance = (delta * delta).mean()
    result = (float(scale) * delta / np.sqrt(variance + float(EPSILON)) + float(bias)).astype(np.float16)
    return result, float(variance)


def ulp_distance(a, b):
    def order(v):
        bits = v.view(np.uint16).astype(np.int32)
        magnitude = bits & 0x7fff
        return np.where(bits & 0x8000, -magnitude, magnitude)
    return np.abs(order(a) - order(b))


def verify(shapes):
    result = []
    rng = np.random.default_rng(20261201)
    # Plans d'une vraie taille à la fois, sans produire de tenseur vidéo ou de capture.
    for count in sorted({h * w for _, _, h, w in shapes} | {1, 129}):
        region = np.arange(count, dtype=np.int32)
        cases = {
            "flat": (np.full(count, 4096, dtype=np.float16), np.float16(-1.75), np.float16(0.375)),
            "near_constant_high": ((np.float32(4096) + (region % 3 == 0) * 4).astype(np.float16),
                                   np.float16(1), np.float16(0)),
            "near_constant_epsilon": ((np.float32(0.5) + (region % 7 == 0) * 2.0**-11).astype(np.float16),
                                      np.float16(1), np.float16(0)),
            "near_constant_sparse_outlier": ((np.float32(-2048) + (region == count - 1) * 1).astype(np.float16),
                                             np.float16(1), np.float16(0)),
            "signed_data": (rng.uniform(-8, 12, size=count).astype(np.float16), np.float16(-1.25), np.float16(0.25)),
        }
        for label, (values, scale, bias) in cases.items():
            got, variance = compute_shader(values, scale, bias)
            wanted, expected_variance = oracle(values, scale, bias)
            max_ulps = int(ulp_distance(got, wanted).max())
            require(np.isfinite(got).all() and max_ulps <= 1, f"borne FP16 du témoin indépendant {count} {label}")
            if label == "flat":
                require(variance == 0 and np.all(got == bias) and max_ulps == 0, f"aplat {count}")
            result.append({"case": label, "spatial": count, "max_ulp16": max_ulps,
                           "different_bits": int(np.count_nonzero(got.view(np.uint16) != wanted.view(np.uint16))),
                           "variance_fp32": variance, "variance_oracle_fp64": expected_variance,
                           "max_abs_fp16": float(np.max(np.abs(got.astype(np.float32) - wanted.astype(np.float32))))})
    mutant = (4096 + (np.arange(138240) == 138239) * 4).astype(np.float16)
    x = mutant.astype(np.float32)
    naive = np.mean(x * x, dtype=np.float32) - np.mean(x, dtype=np.float32)**2
    _, correct = oracle(mutant, np.float16(1), np.float16(0))
    require(abs(float(naive) - correct) > 0.1 * correct, "contre-épreuve de variance")
    return result, {"spatial": mutant.size, "variance_moments_fp32": float(naive), "variance_fp64": correct}


def main():
    binaries = compile_glsl()
    model, shapes = inventory()
    rows, negative = verify(shapes)
    receipt = {"scope": "Shader GLSL Vulkan et oracle CPU, aucun GPU", "gpu_accessed": False,
               "shader": binaries, "models": model, "shapes": shapes, "onnx_version": onnx.__version__,
               "oracle": "NumPy FP64, variance de population et conversion FP16 indépendante",
               "cases": rows, "counterexample_raw_moments": negative}
    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(f"InstanceNormalization validé Vulkan 1.3, {len(shapes)} signatures, {len(rows)} cas CPU")


if __name__ == "__main__":
    main()
