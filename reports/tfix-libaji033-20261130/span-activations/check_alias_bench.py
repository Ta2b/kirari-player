#!/usr/bin/env python3
"""Parité brute et ABBA séquentiel du microbanc SPAN, sous verrou GPU externe."""

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys


HEADER = struct.Struct("<5I")  # bloc, début, fin, largeur, canaux (Linux little-endian)
BAD_HALF_EXP = bytes(int((n & 0x7c) == 0x7c) for n in range(256))
CHUNK = 1 << 20


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fields(log, prefix):
    result = [line.removeprefix(prefix).split() for line in log.splitlines() if line.startswith(prefix)]
    require(len(result) == 1, f"une ligne {prefix!r} attendue")
    return dict(word.split("=", 1) for word in result[0])


def allocation(log, mode, c, h, w):
    row = fields(log, "alias-layout ")
    offsets = [int(x) for x in row.pop("offsets").split(",")]
    layout = {k: int(v) for k, v in row.items()}
    require(layout.keys() >= {"c", "fh", "fw", "rolling", "step", "bytes", "blocks", "fused"},
            "champs de disposition manquants")
    require((layout["c"], layout["fh"], layout["fw"]) == (c, h // 2, w // 2), "forme effective différente")
    align = lambda n: ((n + 255) // 256) * 256
    full = align(h // 2 * (w // 2) * c * 2)
    rolling = layout["rolling"]
    require((0 < rolling < h // 2) if mode == "compact" else rolling == 0, "anneau non conforme")
    step = align((rolling or h // 2) * (w // 2) * c * 2)
    indices = (0, 1, 1, 2, 3) if mode == "alias" else (0, 1, 2, 3, 4)
    require(offsets == [0] + [full + i * step for i in indices], "offsets liés inattendus")
    requested = full + (max(indices) + 1) * step
    memory = {k: int(v) for k, v in fields(log, "alias-allocation ").items()}
    require(layout["step"] == step and layout["bytes"] == requested == memory["requested"],
            "cudaMalloc demandé et plages divergents")
    return {"mode": mode, "layout": layout, "offsets": offsets, "allocation": memory,
            "free_delta": memory["free_before"] - memory["free_after"], "full_tensor": full}


def read_exact(file, size):
    blob = file.read(size)
    require(len(blob) == size, f"sortie tronquée : {len(blob)} / {size} octets")
    return blob


def compare_chunk(a, b, count, at, digest):
    for offset in range(0, count, CHUNK):
        length = min(CHUNK, count - offset)
        left, right = read_exact(a, length), read_exact(b, length)
        require(left == right, f"différence brute FP16 {at}, à partir de l'octet {offset}")
        require(1 not in left[1::2].translate(BAD_HALF_EXP), f"NaN ou Inf {at}")
        digest.update(left)


def compare_gates(a, b, layout):
    layers = layout["blocks"] - layout["fused"]
    coverage = [0] * layers
    sha = hashlib.sha256()
    while header := a.read(HEADER.size):
        require(len(header) == HEADER.size and header == read_exact(b, HEADER.size), "en-têtes de portes")
        layer, start, end, width, channels = HEADER.unpack(header)
        require(layer < layers and coverage[layer] == start < end <= layout["fh"] and
                width == layout["fw"] and channels == layout["c"], "plage de porte inattendue")
        sha.update(header)
        compare_chunk(a, b, (end - start) * width * channels * 2, (layer, start, end), sha)
        coverage[layer] = end
    require(not b.read(1) and coverage == [layout["fh"]] * layers, "couverture incomplète des portes")
    return sha.hexdigest()


def compare_output(a, b, pixels):
    a.seek(0)
    b.seek(0)
    sha = hashlib.sha256()
    compare_chunk(a, b, pixels * 24, "sortie", sha)
    require(not a.read(1) and not b.read(1), "taille finale FP16 inattendue")
    return sha.hexdigest()


@contextmanager
def anonymous(name):
    fd = os.memfd_create(name, flags=os.MFD_CLOEXEC)
    with os.fdopen(fd, "w+b", buffering=0) as file:
        yield file


def fdpath(fd):
    return f"/proc/self/fd/{fd}"


def command(args, mode, output, *extra):
    return [str(args.runner), str(args.model), str(args.height), str(args.width), str(args.input), output,
            "--fp16", "--alias-workspace", mode, "--alias-output-f16", *args.route, *extra]


@contextmanager
def launch(args, name, mode, output, *extra, fds=()):
    cmd = command(args, mode, output, *extra)
    print(json.dumps({"commande": cmd}), flush=True)
    log_path = args.logs / f"{name}.log"
    with log_path.open("xb") as log:
        p = subprocess.Popen(cmd, pass_fds=fds, stdout=log, stderr=subprocess.STDOUT)
        try:
            yield p
        except BaseException:
            if p.poll() is None:
                p.terminate()
            p.wait()
            raise
        require(p.wait() == 0, f"échec : {log_path}")


def fact(args, name, mode):
    result = allocation((args.logs / f"{name}.log").read_text(), mode, args.channels, args.height, args.width)
    require_route(result, args.expected_route, args.expect_fused)
    return result


def require_route(result, route, fused):
    actual = result["layout"]
    expected = {"vertical": int(route != "direct"), "unrolled": int(route == "vertical-unrolled"),
                "c2_direct": int(route == "vertical-c2-direct"),
                "direct_relu": int(route == "vertical-direct-relu")}
    if fused is not None:
        expected["fused"] = fused
    require(all(actual.get(key) == value for key, value in expected.items()),
            f"route effective inattendue : {route=} {fused=} {actual=}")


def matched(a, b):
    left = dict(a["layout"])
    right = dict(b["layout"])
    require(left.pop("bytes") - right.pop("bytes") == a["full_tensor"] and left == right,
            "A/B : taille ou chemin effectif différents")


def independent_oracle(args, output):
    import numpy as np

    spec = importlib.util.spec_from_file_location("span_justesse_cpu", args.cpu_oracle)
    require(spec is not None and spec.loader is not None, "module de référence inaccessible")
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    entry = np.fromfile(args.input, dtype="<f4").astype("<f2").reshape(1, 3, args.height, args.width)
    output.seek(0)
    pixels = np.fromfile(output, dtype="<f2").reshape(1, 3, 2 * args.height, 2 * args.width)
    reference = oracle.reference(args.model, entry)
    require(reference.shape == pixels.shape, "forme de l'oracle FP32 inattendue")
    psnr, worst, nonfinite = oracle.ecart(pixels, reference)
    require(nonfinite == 0, "valeur non finie face à l'oracle")
    return {"psnr_db": psnr if math.isfinite(psnr) else "inf", "max_abs": worst, "nonfinite": nonfinite}


def parity(args):
    with anonymous("span-gates-A") as trace, anonymous("span-output-A") as a, anonymous("span-output-B") as b:
        with launch(args, "A-eager", "separate", fdpath(a.fileno()), "--alias-poison", "60",
                    "--alias-gate-trace", fdpath(trace.fileno()), fds=(a.fileno(), trace.fileno())):
            pass
        fa = fact(args, "A-eager", "separate")
        trace.seek(0)
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb") as streamed, os.fdopen(write_fd, "wb") as writer:
            with launch(args, "B-eager", "alias", fdpath(b.fileno()), "--alias-poison", "165",
                        "--alias-gate-trace", fdpath(write_fd), fds=(b.fileno(), write_fd)):
                writer.close()
                gates_sha = compare_gates(trace, streamed, fa["layout"])
        fb = fact(args, "B-eager", "alias")
        matched(fa, fb)
        output_sha = compare_output(a, b, args.height * args.width)
        trace.close()

        for label, mode, poison in (("A", "separate", "165"), ("B", "alias", "60")):
            b.truncate(0)
            with launch(args, f"{label}-graph", mode, fdpath(b.fileno()), "--bench", "1",
                        "--alias-poison", poison, fds=(b.fileno(),)):
                pass
            require(fact(args, f"{label}-graph", mode)["layout"] == (fa if label == "A" else fb)["layout"],
                    "route graphe différente de la route trace")
            require(output_sha == compare_output(a, b, args.height * args.width), "sortie graphe divergente")
        proof = {"A": fa, "B": fb, "gate_sha256": gates_sha, "output_sha256": output_sha,
                 "parite_eager_portes_sortie_et_rejeu_graphe": "mot pour mot"}
        if args.cpu_oracle is not None:
            proof["oracle_ORT_FP32_A_et_B"] = independent_oracle(args, a)
        print(json.dumps(proof))


def percentile(samples, q):
    return sorted(samples)[math.ceil(q * len(samples)) - 1]


def parity_compact(args):
    with anonymous("span-output-A") as a, anonymous("span-output-compact") as b:
        with launch(args, "A-graph", "separate", fdpath(a.fileno()), "--bench", "1", fds=(a.fileno(),)):
            pass
        with launch(args, "compact-graph", "compact", fdpath(b.fileno()), "--bench", "1", fds=(b.fileno(),)):
            pass
        print(json.dumps({"A": fact(args, "A-graph", "separate"),
                          "repli": fact(args, "compact-graph", "compact"),
                          "output_sha256": compare_output(a, b, args.height * args.width),
                          "parite_repli_graphe": "mot pour mot"}))


def abba(args):
    a, b = ("separate", "alias") if args.phase == "abba" else ("separate", "compact")
    results = {a: [], b: []}
    for round_num in range(1, args.rounds + 1):
        for index, mode in enumerate((a, b, b, a), 1):
            name = f"{round_num:02}-{index}-{mode}"
            sample_file = args.logs / f"{name}.ms"
            with launch(args, name, mode, os.devnull, "--bench", str(args.samples),
                        "--alias-times", str(sample_file)):
                pass
            facts = fact(args, name, mode)
            values = [float(x) for x in sample_file.read_text().splitlines()]
            require(len(values) == args.samples and all(math.isfinite(x) and x > 0 for x in values),
                    "échantillons non valides")
            facts["ms"] = {f"p{int(q * 100)}": percentile(values, q) for q in (0.5, 0.95, 0.99)}
            results[mode].append(facts)
        if b == "alias":
            for left in results[a][-2:]:
                for right in results[b][-2:]:
                    matched(left, right)
    aggregate = {mode: {"free_delta": statistics.median(x["free_delta"] for x in passes),
                        **{k: statistics.median(x["ms"][k] for x in passes) for k in ("p50", "p95", "p99")}}
                 for mode, passes in results.items()}
    savings = aggregate[a]["free_delta"] - aggregate[b]["free_delta"]
    p95_change = aggregate[b]["p95"] / aggregate[a]["p95"] - 1
    print(json.dumps({"passages": results, "medianes_des_passages": aggregate, "octets_recuperes": savings,
                      "degradation_p95": p95_change, "porte_locale_alias": (b == "alias" and p95_change <= .02
                      and savings >= .9 * results[a][0]["full_tensor"])}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("parity", "abba", "compact-parity", "compact"))
    cli.add_argument("runner", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("height", type=int)
    cli.add_argument("width", type=int)
    cli.add_argument("channels", type=int, choices=(48, 64))
    cli.add_argument("input", type=Path)
    cli.add_argument("logs", type=Path)
    cli.add_argument("--rounds", type=int, default=5)
    cli.add_argument("--samples", type=int, default=300)
    cli.add_argument("--route", choices=("direct", "vertical", "vertical-unrolled", "vertical-c2-direct",
                                       "vertical-direct-relu"), required=True)
    cli.add_argument("--expect-fused", type=int, choices=(0, 1))
    cli.add_argument("--band", type=int)
    cli.add_argument("--shared", choices=("auto", "on", "off"), default="auto")
    cli.add_argument("--cpu-oracle", type=Path, help="justesse_cpu.py du même arbre, phase parity seulement")
    args = cli.parse_args()
    require(args.width > 0 and args.height > 0 and not (args.width % 2 or args.height % 2), "entrée paire")
    require(args.rounds > 0 and 0 < args.samples <= 10_000, "nombre d'échantillons hors bornes")
    require(args.input.stat().st_size == 12 * args.height * args.width, "taille de l'entrée NCHW f32")
    require(args.cpu_oracle is None or args.phase == "parity", "oracle CPU seulement pour la parité A/B")
    require(sys.byteorder == "little" and hasattr(os, "memfd_create"), "Linux little-endian seulement")
    args.logs.mkdir(parents=True, exist_ok=False)
    args.expected_route = args.route
    args.route = ["--no-winograd" if args.route == "direct" else f"--winograd-{args.route}"]
    if args.band is not None:
        args.route += ["--band", str(args.band)]
    if args.shared != "auto":
        args.route += ["--shared-weights" if args.shared == "on" else "--no-shared-weights"]
    {"parity": parity, "compact-parity": parity_compact, "abba": abba, "compact": abba}[args.phase](args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
