#!/usr/bin/env python3
"""Pilote diagnostic des variantes résidentes ; --plan n'ouvre aucun GPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent
PORTABLE = COMMON / "ncnn-mnn"
OTHER = COMMON / "iree-burn"
PY = "/home/ta2b/.local/share/kirari-modelopt/venv/bin/python"
NCNN = Path("/tmp/kirari-ncnn-mnn.2OnqRB/ncnn_vulkan-service")
MROOT = Path("/dev/shm/kirari-mnn-source.1KvvnM")
MNN = MROOT / "mnn_vulkan_timing"
MLIB = MROOT / "attested-buffer/libMNN.so"
TRT = Path("/tmp/kirari-portable-trt.FsaJf5/trt_f16_runner-service")
SCRATCH = Path("/dev/shm/kirari-portable-trt.Bhl6YL")
BURN = Path("/dev/shm/kirari-burn-SgNWiz/target/debug/resident_service")
BINARIES = {
    NCNN: "d5e53eda8a01ebb6c609ea32204b7574e314b5bf483ed354f20ea3834e763b6c",
    MNN: "73ff87140276e262ffc3855f6142097ce25089a07871bad3010dc9794fee7917",
    MLIB: "d4d10820664264354162b54745382e204cfaf2356e7804c9afade47bc394a223",
    TRT: "9f56ced0ef841664e23032255b32efba97a5771ec3ad85c882143f3cc375c1c1",
    BURN: "c36355de03df3ba9b2020f1685adc387d9ad3050d6393e6c1dd64bfb9e5e5913",
}
CASES = (("tfix", "temporalfix-b2", "temporalfix"), ("span", "span-c64-b4", "span"),
         ("rife", "rife425-b4", "rife"))
FAMILIES = ("ncnn-fp32", "trt-fp16", "mnn-fp32", "iree-fp16", "ncnn-fp16-storage", "burn-fp16")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cell(case, family):
    stem, fixture, short = case
    if family.startswith(("ncnn-", "mnn-")):
        backend, precision = family.split("-", 1)
        command = ["bash", str(PORTABLE / "resident-service.sh"), "--authorized-gpu",
                   backend, stem, precision, str(NCNN if backend == "ncnn" else MNN)]
        if backend == "mnn":
            command.append(str(MLIB))
        output = PORTABLE / "logs" / f"{stem}.{backend}.{precision}.service-diagnostic.json"
    elif family == "trt-fp16":
        prior = HERE / "logs" / f"{SCRATCH.name}.{fixture}.qualification.json"
        command = [PY, "-B", str(HERE / "trt_probe.py"), "qualify", "--authorized-gpu", fixture,
                   "--scratch", str(SCRATCH), "--runner", str(TRT), "--diagnostic-timing",
                   "--service-reps", "10", "--warmups", "3", "--events-reps", "10", "--previous", str(prior)]
        output = HERE / "logs" / f"{SCRATCH.name}.{fixture}.service-diagnostic.json"
    else:
        backend = family.split("-")[0]
        output = OTHER / "artifacts" / f"{short}.{backend}.service.json"
        command = [PY, "-B", str(OTHER / "resident_service.py"), "--case", short,
                   "--backend", backend, "--out", str(output), "--local-authorized"]
        if backend == "burn":
            command += ["--binary", str(BURN)]
    return {"fixture": fixture, "family": family, "argv": command, "receipt": str(output)}


def schedule(include_arithmetic):
    # Décaler les familles entre les modèles ; ordre des modèles inversé une
    # ligne sur deux. Chaque couple distinct est exécuté une seule fois.
    families = FAMILIES + (("ncnn-fp16-arithmetic",) if include_arithmetic else ())
    rows = []
    for round_id in range(len(families)):
        indices = range(3) if round_id % 2 == 0 else reversed(range(3))
        for j in indices:
            rows.append(cell(CASES[j], families[(round_id + 2 * j) % len(families)]))
    assert len(rows) == 3 * len(families)
    assert len({(row["fixture"], row["family"]) for row in rows}) == len(rows)
    return rows


def telemetry():
    command = ["nvidia-smi", "--id=0",
        "--query-gpu=index,uuid,name,driver_version,pstate,temperature.gpu,power.draw,clocks.sm,clocks.mem,"
        "utilization.gpu,utilization.memory,utilization.decoder,utilization.encoder,memory.used,memory.total",
        "--format=csv"]
    raw = subprocess.check_output(command, text=True, timeout=10)
    if "GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31" not in raw or "NVIDIA GeForce RTX 4070 Ti" not in raw:
        raise RuntimeError("télémétrie RTX attendue indisponible")
    return {"monotonic_ns": time.monotonic_ns(), "csv": raw}


def samples_ms(row):
    result = json.loads(Path(row["receipt"]).read_text())
    family = row["family"]
    if family.startswith(("ncnn-", "mnn-")):
        if family.endswith("fp32"):
            if result.get("pass") is not True:
                raise ValueError("garde FP32 refusée")
        elif result.get("functional_output_finite_and_shaped") is not True:
            raise ValueError("sortie FP16 non fonctionnelle")
        sample = result["runtime"]["diagnostic_timing"]["samples"]
    elif family == "trt-fp16":
        if result.get("functional_output_finite_and_shaped") is not True:
            raise ValueError("sortie TRT non fonctionnelle")
        sample = result["diagnostic_timing"]["samples"]
    else:
        if family == "burn-fp16" and result.get("status") != "diagnostic-executed":
            raise ValueError("garde Burn refusée")
        if family == "iree-fp16" and result["activation_gate"]["status"] != "pass":
            raise ValueError("garde même variante IREE refusée")
        sample = [v / 1000.0 for v in result["series_us"]]
    if len(sample) != 10 or not all(math.isfinite(v) and v > 0 for v in sample):
        raise ValueError("série invalide")
    return sample


def percentile(values, quantile):
    values = sorted(values)
    rank = (len(values) - 1) * quantile
    lower = int(rank)
    return values[lower] + (rank - lower) * (values[min(lower + 1, len(values) - 1)] - values[lower])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--authorized-gpu", action="store_true")
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--include-ncnn-arithmetic", action="store_true")
    scope.add_argument("--family-only", choices=["ncnn-fp16-arithmetic"])
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--max-cells", type=int)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    full = ([cell(case, args.family_only) for case in CASES] if args.family_only
            else schedule(args.include_ncnn_arithmetic))
    if not 0 <= args.start_index < len(full):
        p.error("index hors planning")
    if args.max_cells is not None and not 1 <= args.max_cells <= 6:
        p.error("tranche limitée à six cellules")
    if args.authorized_gpu and args.max_cells is None:
        p.error("--max-cells requis, six au maximum")
    rows = full[args.start_index:args.start_index + args.max_cells] if args.max_cells else full[args.start_index:]
    if args.plan:
        print(json.dumps(rows, indent=2))
        return 0
    if (args.out is None or args.out.resolve().parent != HERE / "logs"
            or not args.out.name.startswith("resident-series-") or args.out.suffix != ".jsonl"):
        p.error("journal neuf sous trt-witness/logs requis")
    if args.out.exists() or any(Path(row["receipt"]).exists() for row in rows):
        p.error("un reçu existe : aucun écrasement ni reroll")
    attempted = set()
    for journal in (HERE / "logs").glob("resident-series-*.jsonl"):
        for line in journal.read_text().splitlines():
            entry = json.loads(line)
            if entry.get("event") in ("cell-start", "cell"):
                attempted.add((entry["fixture"], entry["family"]))
    if any((row["fixture"], row["family"]) in attempted for row in rows):
        p.error("un couple a déjà été tenté, même si le préflight n'a pas produit de reçu")
    for path, digest in BINARIES.items():
        if sha(path) != digest:
            p.error(f"binaire différent : {path}")
    with args.out.open("x") as stream:
        def write(entry):
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
            stream.flush()
        write({"event": "begin", "scope": "resident host service, descriptive only", "plan": rows,
               "start_index": args.start_index, "total_cells": len(full),
               "gpu_before": telemetry()})
        failures = 0
        for index, row in enumerate(rows, start=args.start_index):
            observation = row | {"event": "cell", "index": index, "gpu_before": telemetry()}
            # Inscrire avant de lancer : même un arrêt brutal laisse la tentative.
            write({"event": "cell-start", "index": index, "fixture": row["fixture"], "family": row["family"]})
            try:
                # Les sous-ordres obtiennent tous les deux verrous. Le planning
                # de campagne réserve ce créneau global ; aucune triple serrure.
                process = subprocess.run(row["argv"], capture_output=True, text=True, timeout=240)
                observation["returncode"] = process.returncode
                observation["stderr_tail"] = process.stderr[-4000:]
                if process.returncode:
                    if row["family"].startswith(("ncnn-", "mnn-")):
                        raw_stderr = Path(row["receipt"]).with_suffix(".stderr")
                        if raw_stderr.exists():
                            observation["stderr_tail"] = raw_stderr.read_text()[-4000:]
                    raise RuntimeError("sous-ordre refusé; aucun rejeu")
                values = samples_ms(row)
                observation["samples_ms"] = values
                observation["summary_ms"] = {f"p{q}": percentile(values, q / 100) for q in (50, 95, 99)}
                observation["status"] = "descriptive-only"
                observation["receipt_sha256"] = sha(Path(row["receipt"]))
            except Exception as ex:
                failures += 1
                observation.update(status="failed-no-reroll", reason=str(ex))
                if Path(row["receipt"]).exists():
                    observation["receipt_sha256"] = sha(Path(row["receipt"]))
            observation["gpu_after"] = telemetry()
            write(observation)
            print(f"{index+1}/{len(full)} {row['fixture']} {row['family']} {observation['status']}", flush=True)
        write({"event": "end", "failures": failures, "gpu_after": telemetry()})
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
