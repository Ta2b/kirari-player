#!/usr/bin/env python3
"""Prévol et parité GPU par tuiles des 134 modules MLIR Conv/ConvTranspose."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mlir_conv_corpus import LOCAL, ROOT, invocations, need, sha  # noqa: E402

UP = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130/span-vertical-port"
ROUTES = HERE.parent.parent / "shaders-convolution-v2/receipt.json"
JOBS = ROOT / "build/chantier-nvidia/port-convolutions-fixed-v1/jobs.json"
MLIR = HERE.parent / "mlir-corpus-cpu.json"
TYPES = {"f16": np.dtype("<f2"), "f32": np.dtype("<f4")}


def load_weights(job, cfg):
    model_path = Path(job["path"])
    need(sha(model_path) == job["sha256"], "ONNX fixe modifié")
    model = onnx.load(model_path)
    graph = model.graph
    need(len(graph.node) == len(graph.input) == len(graph.output) == 1, "ONNX attendu à un seul opérateur")
    node = graph.node[0]
    need(node.op_type == cfg["op"] and len(node.input) in (2, 3), "opérateur ONNX fixe différent")
    constants = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    weights = constants[node.input[1]]
    bias = constants[node.input[2]] if len(node.input) == 3 else None
    for array, expected in ((weights, cfg["weight"]), (bias, cfg["bias"])):
        need((array is None) == (expected is None), "constante facultative différente")
        if array is not None:
            dtype = TYPES["f16" if expected["dtype"] == "FLOAT16" else "f32"]
            need(array.dtype == dtype and list(array.shape) == expected["shape"] and np.isfinite(array).all()
                 and hashlib.sha256(array.tobytes()).hexdigest() == expected["sha256"], "constante ONNX différente")
    return weights, bias


def input_value(index, salt):
    code = np.asarray(index, dtype=np.uint32) ^ np.uint32(salt)
    code = (code ^ (code >> np.uint32(16))) * np.uint32(0x7FEB352D)
    code = (code ^ (code >> np.uint32(15))) * np.uint32(0x846CA68B)
    return (((code ^ (code >> np.uint32(16))) & np.uint32(63)).astype(np.int32) - 31) / 32.0


def selected_tiles(dims, grid):
    n, _, _, _, co, _, _, *_, groups, _, _, _ = dims
    gx, gy, gz = grid
    z1 = co // groups if groups > 1 else co // 2
    return sorted({(0, 0, 0), (gx - 1, gy - 1, gz - 1), (gx // 2, gy // 2, gz // 2),
                   (gx - 1, 0, z1), (0, gy - 1, (n - 1) * co)})


def scatter_axis(lo, hi, size, tap, stride, dilation, pad):
    """Position de l'entrée puis de sa contribution vers la sortie transposée."""
    shift = pad - dilation * tap
    source = np.arange(max(0, -(-(lo + shift) // stride)), min(size, (hi - 1 + shift) // stride + 1))
    return source, source * stride - shift


def gather_axis(lo, hi, size, tap, stride, dilation, pad):
    target = np.arange(lo, hi)
    source = target * stride + dilation * tap - pad
    valid = (source >= 0) & (source < size)
    return source[valid], target[valid]


def reference_tile(tile, dims, weights, bias, salt):
    _, ci, h, w, co, oh, ow, kh, kw, sy, sx, dy, dx, py, px, groups, transposed, _, half = dims
    bx, by, z = tile
    x0, y0 = bx * LOCAL[0], by * LOCAL[1]
    x1, y1 = min(x0 + LOCAL[0], ow), min(y0 + LOCAL[1], oh)
    batch, channel = divmod(z, co)
    group, local_co = divmod(channel, co // groups)
    cg = ci // groups
    begin = group * cg
    planes = (batch * ci + np.arange(begin, begin + cg, dtype=np.int64)) * h * w
    size = ((y1 - y0), (x1 - x0))
    total = np.zeros(size, dtype=np.float64)
    magnitude = np.zeros(size, dtype=np.float64)
    coords = scatter_axis if transposed else gather_axis
    for ky in range(kh):
        ys, oy = coords(y0, y1, h, ky, sy, dy, py)
        if not len(ys):
            continue
        for kx in range(kw):
            xs, ox = coords(x0, x1, w, kx, sx, dx, px)
            if not len(xs):
                continue
            ws = weights[begin:begin + cg, local_co, ky, kx] if transposed else weights[channel, :, ky, kx]
            index = ys[:, None, None] * w + xs[None, :, None] + planes[None, None, :]
            a = input_value(index, salt)
            out = np.ix_(oy - y0, ox - x0)
            total[out] += a @ ws.astype(np.float64)
            magnitude[out] += np.abs(a) @ np.abs(ws.astype(np.float64))
    if bias is not None:
        total += float(bias[channel])
        magnitude += abs(float(bias[channel]))
    # Borne analytique FP32. Le produit, l'addition et le biais peuvent chacun arrondir.
    gamma_n = (2 * kh * kw * cg + 2) * (2**-24)
    slack = (gamma_n / (1 - gamma_n)) * magnitude
    minimum, maximum = total - slack, total + slack
    if half:
        ref = total.astype(np.float16).astype(np.float32)
        lo = minimum.astype(np.float16).astype(np.float32)
        hi = maximum.astype(np.float16).astype(np.float32)
    else:
        ref = total.astype(np.float32)
        lo = np.nextafter(minimum.astype(np.float32), np.float32(-np.inf))
        hi = np.nextafter(maximum.astype(np.float32), np.float32(np.inf))
    need(np.isfinite(ref).all() and np.isfinite(lo).all() and np.isfinite(hi).all(), "oracle non fini")
    idx = (z * oh + np.arange(y0, y1)[:, None]) * ow + np.arange(x0, x1)[None, :]
    return list(zip(idx.ravel().tolist(), ref.ravel().tolist(), lo.ravel().tolist(), hi.ravel().tolist(), strict=True))


def write_fixture(directory, job, cfg, module, salt):
    dims, wt, bt, out, grid = invocations(cfg)
    need(module["local"] == LOCAL and module["grid"] == grid, "grille MLIR différente")
    weights, bias = load_weights(job, cfg)
    bindings = module["bindings"]
    _, ci, h, w, co, oh, ow, *_ = dims
    input_size, output_size = math.prod(cfg["shape"]), math.prod(cfg["output_shape"])
    need(bindings["x"] == {"binding": 0, "elements": input_size, "type": wt}
         and bindings["w"] == {"binding": 1, "elements": weights.size, "type": wt}
         and bindings["out"] == {"binding": 3 if bias is not None else 2, "elements": output_size, "type": out}
         and (bindings.get("b") == {"binding": 2, "elements": co, "type": bt} if bias is not None else "b" not in bindings),
         "bindings MLIR incohérents")
    tiles = selected_tiles(dims, grid)
    samples = [e for tile in tiles for e in reference_tile(tile, dims, weights, bias, salt)]
    written = {index for index, *_ in samples}
    edges = [0, output_size - 1, *range(0, output_size, max(output_size // 47, 1))]
    for index in written:
        if index % ow in (0, ow - 1):
            edges += [index + 1, index - 1, index + ow, index - ow, index + oh * ow, index - oh * ow]
    guards = sorted(set(edges) - written)
    guards = [i for i in guards if 0 <= i < output_size]
    need(guards and len(samples) == len(written) and input_size >= ci * h * w, "couverture ou sentinelles invalides")
    weights.tofile(directory / "weights.bin")
    if bias is not None:
        bias.tofile(directory / "bias.bin")
    header = [input_size, output_size, weights.nbytes, bias.nbytes if bias is not None else 0,
              int(wt == "f16"), int(out == "f16"), salt, *grid, len(tiles), len(samples), len(guards)]
    with (directory / "case.txt").open("w") as f:
        f.write("KIRARI_MLIR_PARITY_V1 " + " ".join(map(str, header)) + "\n")
        for tile in tiles:
            f.write(" ".join(map(str, tile)) + "\n")
        for index, ref, lo, hi in samples:
            f.write(f"{index} {ref:.9g} {lo:.9g} {hi:.9g}\n")
        for guard in guards:
            f.write(f"{guard}\n")
    return len(tiles), len(samples), len(guards), sum(
        resource["elements"] * TYPES[resource["type"]].itemsize for resource in bindings.values())


def smoke_cases(names, configs, mlir):
    def size(name):
        bindings = mlir["modules"][mlir["routes"][name]["module"]]["bindings"]
        return sum(resource["elements"] * TYPES[resource["type"]].itemsize for resource in bindings.values()), name

    need_modes = [
        lambda c: c["op"] == "Conv" and c["shape"][0] > 1 and c["output_shape"][2] % 2,
        lambda c: c["op"] == "ConvTranspose" and c["shape"][2] % 2,
        lambda c: c["attributes"]["group"] > 1,
        lambda c: c["op"] == "Conv" and c["attributes"]["strides"] == [2, 2],
        lambda c: c["weight"]["dtype"] == "FLOAT" and c["bias"] is None,
        lambda c: c["weight"]["dtype"] == "FLOAT16" and c["bias"] is None and c["attributes"]["group"] == 1,
    ]
    return sorted({min((name for name in names if mode(configs[name])), key=size) for mode in need_modes}, key=size)


def run(args):
    mlir = json.loads(MLIR.read_text())
    root = json.loads(ROUTES.read_text())
    jobs = json.loads(JOBS.read_text())["pieces"]
    need(mlir["source"] == sha(ROUTES) and mlir["jobs"] == sha(JOBS) and mlir["routes"].keys() == jobs.keys(),
         "les reçus sources ne correspondent pas")
    by_module = defaultdict(list)
    for name, row in mlir["routes"].items():
        need(row["uses_module"] and row["onnx"] == jobs[name]["sha256"], "provenance ONNX/MLIR incohérente")
        by_module[row["module"]].append(name)
    need(by_module.keys() == mlir["modules"].keys() and len(by_module) == 134, "couverture MLIR incomplète")
    if args.case:
        need(args.selection == "smoke" and args.case in jobs, "cas inconnu ou sélection redondante")
        names = [args.case]
    elif args.selection == "all":
        names = [sorted(routes)[0] for _, routes in sorted(by_module.items())]
    else:
        names = smoke_cases(jobs, root["routes"], mlir)
    need(args.mode == "check" or re.fullmatch(r"[0-9a-fA-F]{32}", args.uuid or ""), "UUID GPU explicite requis")
    out = args.out or (UP / "mlir-parity" / f"{args.mode}-{args.selection}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    trials = []
    for name in names:
        cfg = root["routes"][name]
        row = mlir["routes"][name]
        key = row["module"]
        module = mlir["modules"][key]
        want = args.shaders / module["folder"] / "conv.spv"
        need(sha(want) == module["spirv_sha256"] and module["abi_verified"], "SPIR-V compilé différent")
        with tempfile.TemporaryDirectory(prefix="case-", dir=out.parent) as temp:
            folder = Path(temp)
            salt = int(key[:8], 16)
            tiles, samples, guards, size = write_fixture(folder, jobs[name], cfg, module, salt)
            argv = [args.probe, "check"] if args.mode == "check" else [args.probe, "run", args.uuid]
            proc = subprocess.run([*argv, folder, want], capture_output=True, text=True, timeout=30, check=False)
            trial = {"case": name, "op": cfg["op"], "module": key, "shader": module["spirv_sha256"], "onnx": row["onnx"],
                     "memory_bytes": size, "tiles": tiles, "samples": samples, "guards": guards, "salt": salt,
                     "case_sha256": sha(folder / "case.txt"), "exit": proc.returncode}
            if proc.returncode == 0:
                trial["result"] = json.loads(proc.stdout)
            else:
                trial["stderr"] = proc.stderr
                trial["stdout"] = proc.stdout
            trials.append(trial)
        if proc.returncode:
            break
    success = len(trials) == len(names) and not any(row["exit"] for row in trials)
    proof = {"mode": args.mode, "selection": args.selection, "uuid": args.uuid if args.mode == "run" else None,
             "success": bool(success), "planned": len(names), "checked": len(trials), "mlir_sha256": sha(MLIR),
             "probe_sha256": sha(args.probe), "trials": trials}
    out.write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"mode": args.mode, "checked": len(trials), "planned": len(names),
                      "success": bool(success), "peak_buffer_bytes": max(t["memory_bytes"] for t in trials)}))
    return 0 if success else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "run"))
    parser.add_argument("--selection", choices=("smoke", "all"), default="smoke")
    parser.add_argument("--case", help="identifiant ONNX exact dans le reçu")
    parser.add_argument("--uuid", help="deviceUUID Vulkan, 32 caractères hexadécimaux")
    parser.add_argument("--probe", type=Path, default=UP / "mlir-parity/probe")
    parser.add_argument("--shaders", type=Path, default=UP / "mlir-corpus")
    parser.add_argument("--out", type=Path)
    raise SystemExit(run(parser.parse_args()))
