#!/usr/bin/env python3
"""Abaisse le lot interne de deux images des RIFE opset 16 en lots unitaires."""

import argparse
import copy
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/bench/qualite"))
from fp32 import promote


def attributes(node):
    return {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}


def tensor_shapes(model, height, width):
    pinned = copy.deepcopy(model)
    graph = pinned.graph
    graph.ClearField("value_info")
    graph.output[0].type.tensor_type.ClearField("shape")
    dims = graph.input[0].type.tensor_type.shape.dim
    for dim, size in zip(dims, (1, 11, height, width), strict=True):
        dim.dim_value = size
    graph = onnx.shape_inference.infer_shapes(pinned, strict_mode=True, data_prop=True).graph
    return {
        value.name: tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)
        for value in [*graph.input, *graph.output, *graph.value_info]
        if value.type.tensor_type.HasField("shape")
    }


def lower(model):
    graph = model.graph
    if (
        [(op.domain, op.version) for op in model.opset_import] != [("", 16)]
        or len(graph.input) != 1
        or len(graph.output) != 1
        or graph.input[0].name != "input"
        or graph.output[0].name != "output"
        or tuple(dim.dim_value for dim in graph.input[0].type.tensor_type.shape.dim[:2])
        != (1, 11)
    ):
        raise ValueError("Contrat RIFE attendu : opset 16, entrée input N=1 C=11, sortie output")
    shapes = tensor_shapes(model, 64, 96)
    constants = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            value = attributes(node).get("value")
            if value is not None:
                constants[node.output[0]] = numpy_helper.to_array(value)

    paired = {}
    replacement = []
    changes = Counter()
    tensor_names = {value for node in graph.node for value in (*node.input, *node.output)}
    tensor_names.update(constants)
    tensor_names.update(value.name for value in [*graph.input, *graph.output])

    def fresh(name):
        if name in tensor_names:
            raise ValueError(f"Nom de tenseur déjà utilisé : {name}")
        tensor_names.add(name)
        return name

    def lanes(value):
        return tuple(fresh(f"{value}/kirari_frame_{frame}") for frame in range(2))

    def fail(node):
        raise ValueError(f"Contrat d'abaissement inattendu : {node.name} ({node.op_type})")

    consumers = {name for node in graph.node for name in node.input}
    consumers.update(value.name for value in graph.output)

    for node in graph.node:
        ins, outs = list(node.input), list(node.output)
        paired_inputs = [name for name in ins if name in paired]
        paired_outputs = [
            name for name in outs if len(shapes.get(name, ())) == 4 and shapes[name][0] == 2
        ]
        if not paired_inputs and not paired_outputs:
            if node.op_type == "Split" and any(out not in consumers for out in outs):
                axis = attributes(node).get("axis")
                sections = constants.get(ins[1]) if len(ins) == 2 else None
                if (
                    node.domain or axis != 1 or sections is None
                    or tuple(sections) != (4, 1, 8)
                    or len(shapes.get(ins[0], ())) != 4
                    or shapes[ins[0]][:2] != (1, 13)
                    or [out in consumers for out in outs] != [True, True, False]
                ):
                    fail(node)
                axes = fresh(f"{node.name}/kirari_axes")
                graph.initializer.append(numpy_helper.from_array(np.array([1], dtype=np.int64), axes))
                start = 0
                for out, size in zip(outs[:2], sections[:2], strict=True):
                    bounds = [fresh(f"{out}/kirari_{label}") for label in ("start", "end")]
                    for value, name in zip((start, start + size), bounds, strict=True):
                        graph.initializer.append(numpy_helper.from_array(
                            np.array([value], dtype=np.int64), name
                        ))
                    replacement.append(helper.make_node("Slice", [ins[0], *bounds, axes], [out],
                                                        name=f"{node.name}/{start}"))
                    start += size
                changes["SplitWithUnusedOutput"] += 1
            else:
                replacement.append(node)
            continue

        op = node.op_type
        attrs = attributes(node)
        if node.domain:
            fail(node)
        changes[op] += 1
        if op == "Reshape":
            source, shape = ins
            target, = outs
            reshape = tuple(constants[shape])
            src, dst = shapes[source], shapes[target]
            if (
                len(src) != 4 or len(dst) != 4 or src[2:] != dst[2:]
                or reshape != (*dst[:2], 0, 0) or attrs.get("allowzero", 0) != 0
            ):
                fail(node)
            if src[0] == 1 and dst[0] == 2 and src[1] == 2 * dst[1]:
                pair = paired[target] = lanes(target)
                sections = fresh(f"{target}/kirari_sections")
                graph.initializer.append(numpy_helper.from_array(
                    np.array([dst[1], dst[1]], dtype=np.int64), sections
                ))
                replacement.append(helper.make_node("Split", [source, sections], pair,
                                                    name=node.name, axis=1))
                continue
            if src[0] == 2 and dst[0] == 1 and 2 * src[1] == dst[1]:
                replacement.append(helper.make_node("Concat", paired[source], outs,
                                                    name=node.name, axis=1))
                continue
            fail(node)

        if op == "Split" and attrs.get("axis", 0) == 0:
            if (
                len(ins) != 2 or len(outs) != 2 or paired_inputs != ins[:1] or paired_outputs
                or tuple(constants[ins[1]]) != (1, 1)
            ):
                fail(node)
            for frame, (source, target) in enumerate(zip(paired[ins[0]], outs, strict=True)):
                if shapes[target] != (1, *shapes[ins[0]][1:]):
                    fail(node)
                replacement.append(helper.make_node("Identity", [source], [target],
                                                    name=f"{node.name}/kirari_frame_{frame}"))
            continue

        if paired_outputs != outs:
            fail(node)
        if op in {"Conv", "ConvTranspose", "LeakyRelu", "Cast"}:
            if paired_inputs != ins[:1]:
                fail(node)
        elif op in {"Add", "Mul"}:
            if not paired_inputs or any(
                len(shapes.get(name, ())) != 4 or shapes[name][0] != 1
                for name in ins if name not in paired
            ):
                fail(node)
        elif op == "Transpose":
            if paired_inputs != ins or tuple(attrs["perm"]) != (0, 2, 3, 1):
                fail(node)
        elif op == "Split":
            if paired_inputs != ins[:1] or attrs.get("axis") != 1 or ins[1] not in constants:
                fail(node)
        elif op == "Concat":
            if paired_inputs != ins or attrs.get("axis") != 1:
                fail(node)
        elif op == "GridSample":
            if paired_inputs != ins or attrs != {
                "align_corners": 1, "mode": b"bilinear", "padding_mode": b"border"
            }:
                fail(node)
        else:
            fail(node)

        for out in outs:
            paired[out] = lanes(out)
        for frame in range(2):
            clone = copy.deepcopy(node)
            clone.name = f"{node.name}/kirari_frame_{frame}"
            clone.input[:] = [paired[name][frame] if name in paired else name for name in ins]
            clone.output[:] = [paired[name][frame] for name in outs]
            replacement.append(clone)

    if changes["GridSample"] not in (4, 5) or "output" in paired:
        raise ValueError("Nombre de warps RIFE inattendu")
    # Retire les constantes de forme et sections de Split désormais inutilisées.
    live = {value.name for value in graph.output}
    kept = []
    for node in reversed(replacement):
        if live.intersection(node.output):
            kept.append(node)
            live.update(node.input)
    graph.ClearField("node")
    graph.node.extend(reversed(kept))
    for index in reversed(range(len(graph.initializer))):
        if graph.initializer[index].name not in live:
            del graph.initializer[index]
    graph.ClearField("value_info")
    onnx.checker.check_model(model)
    for height, width in ((64, 96), (1088, 1920)):
        if tensor_shapes(model, height, width).get("output") != (1, 3, height, width):
            raise ValueError("Le graphe abaissé change la forme de sortie")
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lift-fp32", action="store_true")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve() or (
        args.output.exists() and args.source.samefile(args.output)
    ):
        parser.error("La source et la destination doivent être distinctes")
    model = onnx.load(args.source)
    if args.lift_fp32:
        model = promote(model)
    changes = lower(model)
    onnx.save(model, args.output)
    print(json.dumps(dict(sorted(changes.items()))))


if __name__ == "__main__":
    main()
