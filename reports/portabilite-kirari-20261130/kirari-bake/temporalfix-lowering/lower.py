"""Abaisse les lots temporels internes de TemporalFix au profil 540×960."""

import argparse
import copy
import hashlib
from pathlib import Path
import sys

import numpy as np
import onnx as o
import onnxruntime as ort
from onnx import helper as h, numpy_helper as n

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/bench/qualite"))
from fp32 import promote


SOURCE_HASHES = {
    "90deed0d4b672c918e112a760107455a9a1689db22b5b45311b23953ab3dd35f": "s1",
    "9d6c7f6f3d63ebe5b4db0d715f9760c949d7dc1fe8142fce48ccfedcca62a477": "s2",
    "671aa090c89fa048dd3051551fe34f081291a902713831afedafa17fb7dda333": "s3",
}
PROFILE = (1, 21, 540, 960)


def guard(condition, detail=""):
    if not condition:
        raise ValueError(f"Contrat TemporalFix inattendu : {detail}")


def fixed_graph(reference, work):
    pinned = copy.deepcopy(reference)
    pinned.graph.ClearField("value_info")
    for dim, size in zip(pinned.graph.input[0].type.tensor_type.shape.dim, PROFILE, strict=True):
        dim.dim_value = size
    opt = ort.SessionOptions()
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opt.intra_op_num_threads = 1
    opt.optimized_model_filepath = str(work / "basic.onnx")
    ort.InferenceSession(pinned.SerializeToString(), opt, providers=["CPUExecutionProvider"])
    return o.shape_inference.infer_shapes(o.load(opt.optimized_model_filepath),
                                          strict_mode=True, data_prop=True)


def lower(model):
    graph = model.graph
    shapes = {
        value.name: tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)
        for value in [*graph.input, *graph.output, *graph.value_info]
    }
    constants = {tensor.name: n.to_array(tensor) for tensor in graph.initializer}
    nodes = []
    # [N,C,H,W] ou [1,N,C,H,W] devient N valeurs [1,C,H,W].
    lanes = {}
    serial = 0

    def new_name():
        nonlocal serial
        serial += 1
        return f"kirari__{serial}"

    def add_initializer(value):
        name = new_name()
        graph.initializer.append(n.from_array(value, name))
        return name

    def emit(operator, inputs, output=None, **attrs):
        if output is None:
            output = new_name()
        nodes.append(h.make_node(operator, inputs, [output], name=new_name(), **attrs))
        return output

    def shape(name):
        return shapes[name] if name in shapes else constants[name].shape

    def lane_count(dims):
        if len(dims) == 5 and dims[0] == 1:
            return dims[1]
        if len(dims) == 4 and dims[0] in (6, 7):
            return dims[0]
        return 0

    def lane_shape(dims):
        return (1, *dims[-3:]) if lane_count(dims) else dims

    def lane_input(name, index, count):
        if name in lanes:
            guard(len(lanes[name]) == count, name)
            return lanes[name][index]
        if name in constants and lane_count(constants[name].shape):
            value = constants[name]
            guard(lane_count(value.shape) == count, name)
            return add_initializer(value[:, index] if value.ndim == 5 else value[index:index + 1])
        return name

    for node in graph.node:
        inputs = list(node.input)
        output, = node.output
        attrs = {item.name: h.get_attribute_value(item) for item in node.attribute}
        output_shape = shape(output)
        count = lane_count(output_shape)
        operator = node.op_type
        if not count and not any(name in lanes for name in inputs):
            nodes.append(copy.deepcopy(node))
            continue
        input_shape = shape(inputs[0])
        input_count = lane_count(input_shape)
        if operator == "Reshape":
            guard(tuple(constants[inputs[1]]) == output_shape and attrs.get("allowzero", 0) == 0,
                  node.name)
            if input_count and input_count == count and lane_shape(input_shape) == lane_shape(output_shape):
                lanes[output] = lanes[inputs[0]]
            elif not input_count and count == 7 and input_shape == PROFILE and output_shape == (1, 7, 3, *PROFILE[2:]):
                axes = add_initializer(np.array([1], dtype=np.int64))
                frames = []
                for frame in range(7):
                    first = add_initializer(np.array([frame * 3], dtype=np.int64))
                    last = add_initializer(np.array([(frame + 1) * 3], dtype=np.int64))
                    frames.append(emit("Slice", [inputs[0], first, last, axes]))
                lanes[output] = frames
            else:
                raise ValueError(f"Reshape TemporalFix inattendu : {node.name}, {input_shape} → {output_shape}")
        elif operator == "Gather":
            guard(input_count and len(input_shape) == 5 and attrs["axis"] == 1, node.name)
            indexes = constants[inputs[1]]
            if indexes.ndim == 0:
                guard(not count, node.name)
                emit("Identity", [lanes[inputs[0]][indexes.item()]], output)
            else:
                guard(list(indexes) == [0, 1, 2, 4, 5, 6] and count == 6, node.name)
                lanes[output] = [lanes[inputs[0]][index] for index in indexes]
        elif operator == "Unsqueeze":
            guard(input_count == 0 and count == 1 and constants[inputs[1]].tolist() == [1], node.name)
            lanes[output] = [inputs[0]]
        elif operator == "Expand" and len(output_shape) == 5:
            guard(input_count == 1 and count == 6 and tuple(constants[inputs[1]]) == (1, 6, 1, 1, 1),
                  node.name)
            lanes[output] = lanes[inputs[0]] * count
        elif operator == "ReduceSum" and not count:
            guard(input_count == 6 and len(input_shape) == 5 and
                  constants[inputs[1]].tolist() == [1] and attrs["keepdims"] == 0, node.name)
            lanes_to_sum = lanes[inputs[0]]
            total = lanes_to_sum[0]
            for index, value in enumerate(lanes_to_sum[1:], start=1):
                total = emit("Add", [total, value], output if index == 5 else None)
        else:
            guard(count in (6, 7), node.name)
            if operator == "Resize":
                guard(len(inputs) == 4 and inputs[1] == inputs[2] == "" and
                      tuple(constants[inputs[3]]) == output_shape, node.name)
                inputs[3] = add_initializer(np.array(lane_shape(output_shape), dtype=np.int64))
            elif operator == "Expand":
                guard(len(output_shape) == 4 and tuple(constants[inputs[1]]) == output_shape,
                      node.name)
                inputs[1] = add_initializer(np.array(lane_shape(output_shape), dtype=np.int64))
            elif operator == "Concat":
                attrs["axis"] -= len(output_shape) - 4
                guard(attrs["axis"] == 1, node.name)
            elif operator == "ReduceMean":
                guard(len(output_shape) == 5 and constants[inputs[1]].tolist() == [2, 3, 4], node.name)
                inputs[1] = add_initializer(np.array([1, 2, 3], dtype=np.int64))
            elif operator == "Transpose":
                guard(attrs["perm"] == [0, 2, 3, 1], node.name)
            elif operator == "CumSum":
                guard(attrs == {"exclusive": 0, "reverse": 0} and int(constants[inputs[1]]) in (2, 3),
                      node.name)
            else:
                guard(operator in {"Abs", "Add", "Clip", "Conv", "GridSample", "LeakyRelu", "Mul",
                                   "Reciprocal", "ReduceL2", "ReduceSum", "Sigmoid", "Slice", "Sub"},
                      node.name)
            lanes[output] = [
                emit(operator, [lane_input(name, index, count) for name in inputs], **attrs)
                for index in range(count)
            ]

    graph.ClearField("node")
    graph.node.extend(nodes)
    graph.ClearField("value_info")
    live = {name for node in graph.node for name in node.input}
    for index in reversed(range(len(graph.initializer))):
        if graph.initializer[index].name not in live:
            del graph.initializer[index]
    o.checker.check_model(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    guard(digest in SOURCE_HASHES, "empreinte du modèle livré")
    args.work.mkdir()
    original = promote(o.load(args.source))
    guard([(item.domain, item.version) for item in original.opset_import] == [("", 18)],
          "opset ONNX")
    o.save(original, args.work / "source-fp32.onnx")
    graph = fixed_graph(original, args.work)
    lower(graph)
    o.save(graph, args.work / "lowered.onnx")


if __name__ == "__main__":
    main()
