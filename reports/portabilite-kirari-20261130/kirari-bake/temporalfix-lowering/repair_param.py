"""Répare les scans et axes perdus par PNNX pour le profil TemporalFix 540×960."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path


# S1, S2 et S3 ont exactement les mêmes paramètres PNNX/NCNN. Leurs .bin diffèrent.
PNNX_PARAM_SHA256 = "cba58dd51298b7ae136ebbb16d88cede5b208aec2cd94cbd2c894ee59206fbc7"
NCNN_PARAM_SHA256 = "7d7e976bc43f6f1e3f6782743b8d74ec114108e5c5eb9bad4b814c0a65c41d63"


def require(condition):
    if not condition:
        raise ValueError("Structure inattendue des scans et réductions TemporalFix")


def repair(ncnn_param, pnnx_param):
    for content, digest in ((ncnn_param, NCNN_PARAM_SHA256), (pnnx_param, PNNX_PARAM_SHA256)):
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("Empreinte des paramètres TemporalFix générés incompatible")

    axis_layers = {}
    for line in pnnx_param.decode().splitlines()[2:]:
        kind, name, ins, outs, *fields = line.split()
        if kind == "pnnx.Expression" and ins == "0":
            require(outs == "1" and len(fields) == 2 and fields[1] in ("expr=2", "expr=3"))
            axis_layers[name] = int(fields[1][-1])
    require(sorted(axis_layers.values()) == [2, 3])

    lines = ncnn_param.decode().splitlines()
    scan_axes = {}
    removed = set()
    scan_counts = Counter()
    split_source = {}
    output_lines = []
    for line in lines[2:]:
        kind, name, ins, outs, *fields = line.split()
        if name in axis_layers:
            require((kind, ins, outs) == ("pnnx.Expression", "0", "1") and len(fields) == 1)
            scan_axes[fields[0]] = axis_layers[name]
            removed.add(fields[0])
        elif kind == "Split" and fields[0] in scan_axes:
            require((ins, outs) == ("1", "24") and len(fields) == 25)
            scan_axes.update((dst, scan_axes[fields[0]]) for dst in fields[1:])
            removed.update(fields[1:])
        elif kind == "CumSum":
            data, axis_blob, dst = fields
            require((ins, outs) == ("2", "1") and axis_blob in scan_axes)
            axis = scan_axes[axis_blob]
            scan_counts[axis] += 1
            output_lines.append(f"KirariPrefixSum {name} 1 1 {data} {dst} 0={axis}")
        else:
            require(kind != "pnnx.Expression" and not removed.intersection(
                fields[:int(ins) + int(outs)]))
            if kind == "Split":
                require(ins == "1")
                split_source.update((dst, fields[0]) for dst in fields[1:])
            output_lines.append(line)

    require(scan_counts == {2: 24, 3: 24})
    original_layers, original_blobs = map(int, lines[1].split())
    require(original_layers - len(output_lines) == 4 and len(removed) == 50)
    # Chaque dénominateur réduit exactement le vecteur lu en parallèle par le scan.
    scan_input_axes = {}
    for line in output_lines:
        kind, _, _, _, *fields = line.split()
        if kind == "KirariPrefixSum":
            scan_input_axes[split_source[fields[0]]] = int(fields[2][-1]) - 1
    require(len(scan_input_axes) == 48)

    sum_count = norm_count = 0
    for index, line in enumerate(output_lines):
        kind, _, ins, outs, *fields = line.split()
        if kind != "Reduction" or "-23303=0" not in fields:
            continue
        require((ins, outs) == ("1", "1"))
        if "0=8" in fields:
            # ReduceL2 en ONNX réduit les deux composantes du flot sur C.
            axis = 0
            norm_count += 1
        else:
            require("0=0" in fields)
            axis = scan_input_axes.pop(split_source[fields[0]])
            sum_count += 1
        output_lines[index] = line.replace("-23303=0", f"-23303=1,{axis}")
    require(sum_count == 48 and norm_count == 6 and not scan_input_axes)
    return "\n".join([lines[0], f"{len(output_lines)} {original_blobs - len(removed)}",
                      *output_lines]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ncnn_param", type=Path)
    parser.add_argument("pnnx_param", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repaired = repair(args.ncnn_param.read_bytes(), args.pnnx_param.read_bytes())
    with args.output.open("x") as stream:
        stream.write(repaired)


if __name__ == "__main__":
    main()
