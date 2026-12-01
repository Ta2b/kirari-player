#!/usr/bin/env python3
"""Plan ABBA et extraction des timestamps. Ce script ne lance jamais un backend GPU."""
import argparse
import json
import math
from pathlib import Path

import perf_fixture

ROOT = Path(__file__).resolve().parent
OPS = ("conv", "warp", "fused", "split")


def plan(args):
    fixture = args.fixture.resolve()
    scratch = args.outputs.resolve()
    meta = json.loads((fixture/"manifest.json").read_text())
    if meta["atol"] != 1e-5 or meta["rtol"] != 2e-5:
        raise ValueError("gates non conformes")
    for name, digest in meta["sha256"].items():
        if perf_fixture.sha(fixture/name) != digest:
            raise ValueError(f"fixture modifiée : {name}")
    slang = ROOT/"vulkan_perf_probe"
    cube = args.cubecl.resolve()
    shaders = ROOT/"perf-shaders"
    result = {"fixture": str(fixture), "fixture_manifest_sha256": perf_fixture.sha(fixture/"manifest.json"),
              "shape_hwc": meta["shape"], "counts": meta["count"], "batch": args.batch,
              "iterations_per_pass": args.iterations, "passes_per_run": 2, "rounds": args.rounds,
              "expected_device": args.device_name, "gpu_index": args.gpu_index,
              "gate": {"atol": meta["atol"], "rtol": meta["rtol"]},
              "sha256_binaries": {"slang": perf_fixture.sha(slang), "cubecl": perf_fixture.sha(cube)},
              "sha256_shaders": {s.name: perf_fixture.sha(s) for s in sorted(shaders.glob("*.spv"))},
              "quality": [], "steps": []}

    def cmd(backend, op, output, mode, batch):
        if backend == "slang":
            return [str(slang), str(shaders), str(fixture), str(output), str(mode), str(batch), op, args.device_name]
        return [str(cube), str(fixture), str(output), str(mode), str(args.gpu_index), args.device_name, str(batch), op]

    def checker(op, output):
        return ["python3", str(ROOT/"perf_fixture.py"), "check", str(fixture), str(output), "--op", op]

    for op in OPS:
        for backend in ("slang", "cubecl"):
            out = scratch/f"quality-{op}-{backend}"
            result["quality"].append({"backend": backend, "op": op, "command": cmd(backend, op, out, "check", 1),
                "check": checker(op, out), "output": str(out)})
    for op in OPS:
        for round_no in range(args.rounds):
            for position, backend in enumerate(("slang", "cubecl", "cubecl", "slang")):
                run_id = f"{op}-r{round_no+1}-p{position+1}-{backend}"
                out = scratch/run_id
                result["steps"].append({"run_id": run_id, "op": op, "backend": backend,
                    "round": round_no+1, "position": position+1, "output": str(out),
                    "command": cmd(backend, op, out, args.iterations, args.batch),
                    "check": checker(op, out)})
    return result


def percentile(v, fraction):
    if not v:
        raise ValueError("pas de timestamps")
    v = sorted(v)
    p = (len(v)-1) * fraction
    i = math.floor(p)
    return v[i] + (p-i) * (v[min(i+1, len(v)-1)]-v[i])


def summarize(log, op, batch, iterations):
    samples = {1: [], 2: []}
    current = None
    for line in log.read_text().splitlines():
        fields = line.split("\t")
        if fields[0] == "measure":
            if fields != ["measure", op, "batch", str(batch)] or current is not None:
                raise ValueError(f"fenêtre inattendue : {line}")
            current = op
        elif fields[0] in ("gpu_us_1", "gpu_us_2"):
            if current != op:
                raise ValueError("timestamp sans opérateur")
            value = float(fields[1])
            if not math.isfinite(value) or value <= 0:
                raise ValueError("timestamp invalide")
            samples[int(fields[0][-1])].append(value/batch)
    if any(len(s) != iterations for s in samples.values()):
        raise ValueError("nombre de timestamps incomplet")
    merged = samples[1]+samples[2]
    return {"op": op, "batch": batch, "samples_us_per_logical_op": samples,
            "p50_us": percentile(merged,.5), "p95_us": percentile(merged,.95), "p99_us": percentile(merged,.99)}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("fixture", type=Path)
    pl.add_argument("cubecl", type=Path)
    pl.add_argument("outputs", type=Path)
    pl.add_argument("--batch", type=int, default=8)
    pl.add_argument("--iterations", type=int, default=12)
    pl.add_argument("--rounds", type=int, default=2)
    pl.add_argument("--device-name", default="NVIDIA GeForce RTX 4070 Ti")
    pl.add_argument("--gpu-index", type=int, default=0)
    pl.add_argument("--save", type=Path)
    su = sub.add_parser("summarize")
    su.add_argument("log", type=Path)
    su.add_argument("op", choices=OPS)
    su.add_argument("batch", type=int)
    su.add_argument("iterations", type=int)
    args = parser.parse_args()
    if args.mode == "plan":
        if not (1 <= args.batch <= 32 and 1 <= args.iterations <= 200 and 1 <= args.rounds <= 5):
            parser.error("batch/iterations/rounds hors borne")
        result = plan(args)
        if args.save:
            args.save.write_text(json.dumps(result, indent=2)+"\n")
    else:
        result = summarize(args.log, args.op, args.batch, args.iterations)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
