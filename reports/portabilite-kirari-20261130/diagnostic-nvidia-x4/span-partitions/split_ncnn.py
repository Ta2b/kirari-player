#!/usr/bin/env python3
"""Découpe le paquet SPAN Balanced FP32 qualifié sans retravailler ses couches."""

import argparse
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
import struct


PARAM_SHA = "91882e2bd25ff2dadd9966355e9f67d74822d37fe30cf71c5a1d4d01f4112af7"
BIN_SHA = "770c834575db76b670ff0aaad507460c1eef0dc34a2704f45279f3447305a68b"
ONNX_SHA = "b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c"
BOUNDARIES = (0, 12, 21, 30, 39, 48, 57, 66, 76, 80)
BUDGET = 4 * 1024 * 1024
BASE_MANIFEST_SHA = "9ef53efaa0353a557f931d7df94ce75e41658989a926fa44e4686548f19e5953"
SUPPORTED = {"Input", "Reorg", "Convolution", "Split", "TanH", "BinaryOp", "Concat", "PixelShuffle"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Layer:
    kind: str
    names_in: tuple[str, ...]
    names_out: tuple[str, ...]
    params: dict[int, int]
    line: str
    weight_begin: int
    weight_end: int


def parse(package):
    param = package / "model.param"
    weights = package / "model.bin"
    audit = json.loads((package / "manifest.json").read_text())["audit"]
    require(digest(param) == audit["param_sha256"] == PARAM_SHA
            and digest(weights) == audit["weights_sha256"] == BIN_SHA
            and audit["sha256"] == ONNX_SHA and audit["mode"] == "lift-fp32", "Paquet SPAN différent")
    source = Path(audit["source"])
    require(digest(source) == ONNX_SHA, "Poids ONNX historiques différents")
    magic, counts, *lines = param.read_text().splitlines()
    require(magic == "7767517" and counts == "80 99" and len(lines) == 80, "Contrat NCNN différent")
    binary = weights.read_bytes()
    layers = []
    offset = 0
    for line in lines:
        kind, _, ni, no, *fields = line.split()
        ni, no = int(ni), int(no)
        input_names, output_names = tuple(fields[:ni]), tuple(fields[ni:ni + no])
        params = dict(tuple(map(int, option.split("=", 1))) for option in fields[ni + no:])
        require(kind in SUPPORTED and len(output_names) == no, f"Couche non couverte : {line}")
        next_offset = offset
        if kind == "Convolution":
            require(params[0] > 0 and params[6] > 0 and params[5] == 1 and params.get(8, 0) == 0,
                    f"Poids Convolution inconnus : {line}")
            require(struct.unpack_from("<I", binary, offset)[0] == 0, "Weights non FP32")
            # ModelBin lit un tag de quatre octets puis les poids FP32 et le biais FP32 sans tag.
            next_offset += 4 * (1 + params[6] + params[0])
        layers.append(Layer(kind, input_names, output_names, params, line, offset, next_offset))
        offset = next_offset
    require(offset == len(binary) and sum(layer.kind == "Convolution" for layer in layers) == 35,
            "Poids du paquet SPAN non couverts")
    return layers, binary


def shapes(layers):
    dims = {}
    for layer in layers:
        shape_in = [dims[name] for name in layer.names_in]
        w, h, c = shape_in[0] if shape_in else (1920, 1080, 3)
        p = layer.params
        if layer.kind == "Reorg":
            factor = p[0]
            require(p[1] == 0 and w % factor == h % factor == 0, "Réorganisation inattendue")
            w, h, c = w // factor, h // factor, c * factor ** 2
        elif layer.kind == "Convolution":
            kw, kh = p[1], p[11]
            require(p[6] == p[0] * c * kw * kh and p[2] == p[12] == p[3] == p[13] == 1
                    and p[4] == p[14] == kw // 2 == kh // 2, "Forme Convolution inattendue")
            c = p[0]
        elif layer.kind == "BinaryOp":
            require(shape_in == [(w, h, c), (w, h, c)] and p[0] in (0, 2), "Opération binaire inattendue")
        elif layer.kind == "Concat":
            require(p[0] == 0 and all((wi, hi) == (w, h) for wi, hi, _ in shape_in),
                    "Concaténation inattendue")
            c = sum(ci for _, _, ci in shape_in)
        elif layer.kind == "PixelShuffle":
            factor = p[0]
            require(p[1] == 0 and c % factor ** 2 == 0, "PixelShuffle inattendu")
            w, h, c = w * factor, h * factor, c // factor ** 2
        for name in layer.names_out:
            require(name not in dims, f"Sortie en double : {name}")
            dims[name] = (w, h, c)
    require(len(dims) == 99 and dims["out0"] == (3840, 2160, 3), "Forme ou blobs de sortie inattendus")
    return dims


def choose_chunks(costs, limit):
    require(len(costs) + 1 == len(BOUNDARIES) and all(0 < cost <= limit for cost in costs),
            "Une partition de référence dépasse le budget ou n'a pas été mesurée")
    for chunks in range(1, len(costs) + 1):
        choices = []
        for cuts in combinations(range(1, len(costs)), chunks - 1):
            intervals = (0, *cuts, len(costs))
            sums = tuple(sum(costs[i:j]) for i, j in zip(intervals, intervals[1:]))
            if max(sums) <= limit:
                # À nombre de soumissions égal, préférer la répartition la plus éloignée du seuil.
                choices.append((max(sums), sum(value ** 2 for value in sums), intervals, sums))
        if choices:
            _, _, intervals, predicted = min(choices)
            return tuple(BOUNDARIES[i] for i in intervals), predicted
    raise ValueError("Aucun découpage sous la garde NCNN")


def measured_chunks(receipt, limit):
    trace = json.loads(receipt.read_text())
    require(trace["partition_manifest_sha256"] == BASE_MANIFEST_SHA and trace["ncnn_rough_score"] == 62
            and trace["resolution"] == [1920, 1080] and 0 < limit <= BUDGET, "Reçu de groupe incompatible")
    counts = trace["groups_by_endpoint"]
    require(set(counts) == {"a", "b"} and all(
        len(row) == len(BOUNDARIES) - 1 and all(type(value) is int and value > 0 for value in row)
        for row in counts.values()), "Mesures de groupe incomplètes")
    max_costs = tuple(max(a, b) for a, b in zip(counts["a"], counts["b"], strict=True))
    bounds, predicted = choose_chunks(max_costs, limit)
    evidence = {"receipt_sha256": digest(receipt), "groups_budget": limit, "max_baseline_groups": max_costs,
                "predicted_groups_by_partition": predicted, "merged_gpu_measurements": None}
    return bounds, evidence


def split(layers, binary, out, boundaries=BOUNDARIES, merge_evidence=None):
    dims = shapes(layers)
    uses = {"out0": len(layers)}
    for i, layer in enumerate(layers):
        for name in layer.names_in:
            uses[name] = i
    report = []
    out.mkdir()
    for number, (begin, end) in enumerate(zip(boundaries, boundaries[1:])):
        stage = layers[begin:end]
        produced = set()
        external = []
        live = []
        for layer in stage:
            for name in layer.names_in:
                if name not in produced and name not in external:
                    external.append(name)
            for name in layer.names_out:
                require(name in uses, f"Blob inutilisé dans le modèle qualifié : {name}")
                produced.add(name)
                if uses[name] >= end:
                    live.append(name)
        original_inputs = [name for layer in stage if layer.kind == "Input" for name in layer.names_out]
        entries = [f"Input port_{i} 0 1 {name}" for i, name in enumerate(external)]
        lines = entries + [layer.line for layer in stage]
        first, last = stage[0].weight_begin, stage[-1].weight_end
        folder = out / f"part-{number:02d}"
        folder.mkdir()
        param = folder / "model.param"
        weights = folder / "model.bin"
        param.write_text("\n".join(("7767517", f"{len(lines)} {len(produced) + len(external)}", *lines)) + "\n")
        weights.write_bytes(binary[first:last])
        specs = lambda names: [{"name": name, "whc": dims[name], "scalar_bytes": 4,
                                "last_original_consumer": uses[name]} for name in names]
        report.append({"folder": folder.name, "original_layer_range": [begin, end],
                       "inputs": specs(original_inputs + external), "outputs": specs(live),
                       "original_weight_range": [first, last],
                       "param_sha256": digest(param), "bin_sha256": digest(weights),
                       "convolutions": sum(layer.kind == "Convolution" for layer in stage)})
    require(b"".join((out / item["folder"] / "model.bin").read_bytes() for item in report) == binary,
            "Reconcaténation des poids différente")
    save_header(out, report)
    manifest = {
        "schema": 1, "original_onnx_sha256": ONNX_SHA, "original_param_sha256": PARAM_SHA,
        "original_bin_sha256": BIN_SHA, "original_layer_count": len(layers),
        "profile": "Vulkan FP32, même NCNN et mêmes options que le paquet qualifié",
        "budget_reference_groups": BUDGET, "hardware_workgroups": None, "partitions": report,
    }
    if merge_evidence is not None:
        manifest["merge_evidence"] = merge_evidence
    (out / "partitions.json").write_text(json.dumps(manifest, indent=2) + "\n")


def save_header(out, report):
    lines = ["// Généré par split_ncnn.py, conserver les noms de blobs d'origine.", "#pragma once", "",
             "#include <array>", "#include <span>", "#include <string_view>", "",
             "namespace kirari::ncnn_portable::span_partitions {", "",
             "struct Port {", "  std::string_view name;", "  int width, height, channels;", "};", "",
             "struct Part {", "  std::string_view folder;", "  std::span<const Port> inputs, outputs;", "};", ""]
    for i, item in enumerate(report):
        for role in ("inputs", "outputs"):
            lines.append(f"inline constexpr std::array<Port, {len(item[role])}> k{i}_{role}{{{{")
            for port in item[role]:
                w, h, c = port["whc"]
                lines.append(f'  {{"{port["name"]}", {w}, {h}, {c}}},')
            lines.append("}};")
    lines.append(f"inline constexpr std::array<Part, {len(report)}> kParts{{{{")
    for i, item in enumerate(report):
        lines.append(f'  {{"{item["folder"]}", k{i}_inputs, k{i}_outputs}},')
    lines.extend(["}};", "", "}  // namespace kirari::ncnn_portable::span_partitions", ""])
    (out / "span_partitions.h").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--group-receipt", type=Path, help="Mesures du paquet de référence sur la RTX")
    parser.add_argument("--group-limit", type=int, default=BUDGET)
    args = parser.parse_args()
    boundaries, evidence = measured_chunks(args.group_receipt, args.group_limit) if args.group_receipt else (
        BOUNDARIES, None)
    split(*parse(args.package), args.output, boundaries, evidence)
