#!/usr/bin/env python3
"""Six fixtures CubeCL, parité seulement. Le mode sans --execute n'appelle jamais le GPU."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

import fixture

ROOT = Path(__file__).resolve().parent
CASES = ("single", "line", "odd", "medium", "c32", "stress")
OPS = ("conv", "warp", "fused")


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def checked_fixture(case):
    root = ROOT / "fixtures" / case
    manifest_path = root / "manifest.json"
    meta = json.loads(manifest_path.read_text())
    required = {"input.f32", "shape.u32", *(f"{op}.ref.f32" for op in OPS)}
    if set(meta["sha256"]) != required or meta["atol"] != fixture.ATOL or meta["rtol"] != fixture.RTOL:
        raise ValueError(f"Contrat ou seuils inattendus : {case}")
    for name, ref in meta["sha256"].items():
        if fixture.hash_file(root / name) != ref:
            raise ValueError(f"Fixture modifiée : {case}/{name}")
    return root, {"sha256_manifest": fixture.hash_file(manifest_path),
                  "shape_hwc": meta["shape"], "count": meta["count"],
                  "sha256_files": meta["sha256"]}


def campaign(out, index, device, execute):
    runner = ROOT / "cubecl_probe"
    plan = {"created_utc": utc(), "requested_device_exact": device, "discrete_index": index,
            "runner_sha256": fixture.hash_file(runner), "mode": "check_only_no_measure",
            "atol": fixture.ATOL, "rtol": fixture.RTOL, "cases": []}
    for name in CASES:
        source, meta = checked_fixture(name)
        dest = out / name
        command = [str(runner), str(source), str(dest), "check", str(index), device]
        plan["cases"].append({"name": name, **meta, "command": command})
    if not execute:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    # Le coordinateur accorde le créneau et détient le verrou ; aucun retry implicite.
    out.mkdir(parents=False, exist_ok=False)
    write_json(out / "plan.json", plan)
    records = []
    for case in plan["cases"]:
        name = case["name"]
        dest = out / name
        dest.mkdir(exist_ok=False)
        record = {"case": name, "start_utc": utc(), "command": case["command"]}
        print(f"Qualité CubeCL : {name}", flush=True)
        start = time.monotonic()
        try:
            proc = subprocess.run(case["command"], capture_output=True, text=True, timeout=180,
                                  encoding="utf-8", errors="replace")
            (dest / "stdout.txt").write_text(proc.stdout, encoding="utf-8")
            (dest / "stderr.txt").write_text(proc.stderr, encoding="utf-8")
            record["exit_code"] = proc.returncode
            # Un mode qualité ne doit pas produire une mesure GPU.
            has_ticks = any(line.startswith("gpu_us_") or line.startswith("measure\t")
                            for line in proc.stdout.splitlines())
            device_lines = [line for line in proc.stdout.splitlines() if line.startswith("device\t")]
            record["device_report"] = device_lines
            record["unexpected_measure"] = has_ticks
            exact_device = len(device_lines) == 1 and device_lines[0].split("\t")[1] == device
            if proc.returncode == 0 and not has_ticks and exact_device:
                result = fixture.check(ROOT / "fixtures" / name, dest)
                record["oracle"] = result
                record["sha256_outputs"] = {op: fixture.hash_file(dest / f"{op}.out.f32") for op in OPS}
                record["pass"] = result["pass"]
            else:
                record["pass"] = False
        except subprocess.TimeoutExpired as err:
            record["timeout"] = True
            (dest / "stdout.txt").write_bytes(err.stdout or b"")
            (dest / "stderr.txt").write_bytes(err.stderr or b"")
            record["pass"] = False
        except (ValueError, OSError) as err:
            record["error"] = f"{type(err).__name__}: {err}"
            record["pass"] = False
        record["finish_utc"] = utc()
        record["wall_seconds_diagnostic_not_benchmark"] = time.monotonic() - start
        write_json(dest / "receipt.json", record)
        records.append(record)
        if not record["pass"]:
            break  # un défaut JIT/pilote ou de justesse impose d'abord un diagnostic
    summary = {"completed_utc": utc(), "requested_device_exact": device,
               "runner_sha256": plan["runner_sha256"], "atol": fixture.ATOL, "rtol": fixture.RTOL,
               "cases_requested": len(CASES), "cases_run": len(records),
               "cases_passed": sum(r["pass"] for r in records),
               "outputs_passed": sum(sum(x["pass"] for x in r.get("oracle", {}).get("ops", {}).values())
                                     for r in records),
               "pass": len(records) == len(CASES) and all(r["pass"] for r in records),
               "cases": records}
    write_json(out / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, ensure_ascii=False, indent=2))
    return 0 if summary["pass"] else 1


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--device-name", required=True, help="nom exact du GPU, pas une heuristique")
    arg.add_argument("--gpu-index", type=int, default=0)
    arg.add_argument("--out", type=Path, default=ROOT / "cubecl-quality-20261130")
    arg.add_argument("--execute", action="store_true", help="à utiliser seulement sous le verrou GPU accordé")
    opts = arg.parse_args()
    out = opts.out.resolve()
    if out.parent != ROOT or not opts.device_name or opts.gpu_index < 0:
        arg.error("sortie dans le dossier du banc, GPU non vide, index positif ou nul")
    raise SystemExit(campaign(out, opts.gpu_index, opts.device_name, opts.execute))


if __name__ == "__main__":
    main()
