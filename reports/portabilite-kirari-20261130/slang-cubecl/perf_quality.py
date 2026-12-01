#!/usr/bin/env python3
"""Qualification HWC16 à taille représentative et témoins Vulkan, jamais de chrono."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone

import perf_fixture

ROOT = Path(__file__).resolve().parent
WITNESSES = ((64,1), (128,2), (64,4), (128,1), (64,2), (128,4))


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path.write_text(json.dumps(value, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("witness_pack", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("receipts", type=Path)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    fixture = Path(plan["fixture"])
    assert plan["gate"] == {"atol": 1e-5, "rtol": 2e-5}
    assert plan["fixture_manifest_sha256"] == perf_fixture.sha(fixture/"manifest.json")
    assert len(plan["quality"]) == 8
    meta = json.loads((a.witness_pack/"manifest.json").read_text())
    assert meta["fixture_sha256"] == plan["fixture_manifest_sha256"]
    for name, digest in meta["files"].items():
        assert perf_fixture.sha(a.witness_pack/name) == digest
    arms = [(f"{s['backend']}-{s['op']}", s["op"], s["backend"], list(s["command"])) for s in plan["quality"]]
    for wg, pix in WITNESSES:
        name = f"vulkan-witness-wg{wg}-pix{pix}"
        cmd = [str(ROOT/"vulkan_conv_witness"), str(a.witness_pack), str(fixture), "PLACEHOLDER", str(wg), str(pix),
               "check", "1", plan["expected_device"]]
        arms.append((name, "conv", "witness", cmd))
    if not a.execute:
        print(json.dumps({"arms": [x[0] for x in arms], "mode": "check-only", "device": plan["expected_device"]}, indent=2))
        return
    a.receipts.mkdir(exist_ok=False)
    a.scratch.mkdir(exist_ok=True)
    records = []
    started = time.monotonic()
    for name, op, backend, cmd in arms:
        if time.monotonic()-started > 150:
            break
        out = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=a.scratch))
        cmd[2 if backend == "cubecl" else 3] = str(out)
        assert "check" in cmd and plan["expected_device"] in cmd
        receipt = {"arm": name, "backend": backend, "op": op, "command": cmd,
                   "start_utc": stamp(), "binary_sha256": perf_fixture.sha(Path(cmd[0]))}
        dest = a.receipts/name
        dest.mkdir()
        print(f"Qualité HWC16 : {name}", flush=True)
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=45)
            (dest/"stdout.txt").write_text(r.stdout)
            (dest/"stderr.txt").write_text(r.stderr)
            receipt["exit_code"] = r.returncode
            device = [line for line in r.stdout.splitlines() if line.startswith("device\t")]
            receipt["device"] = device
            receipt["unexpected_measure"] = any(line.startswith(("gpu_us_", "measure\t")) for line in r.stdout.splitlines())
            if (r.returncode == 0 and not receipt["unexpected_measure"] and len(device) >= 1 and
                    all(line.split("\t")[1] == plan["expected_device"] for line in device)):
                receipt["oracle"] = perf_fixture.check(fixture, out, op)
                receipt["output_sha256"] = perf_fixture.sha(out/f"{op}.out.f32")
                receipt["pass"] = receipt["oracle"]["pass"]
            else:
                receipt["pass"] = False
        except (subprocess.TimeoutExpired, ValueError, OSError) as err:
            receipt["error"] = f"{type(err).__name__}: {err}"
            receipt["pass"] = False
        receipt["finish_utc"] = stamp()
        if receipt["pass"]:
            # Sorties de 33 Mio vérifiées intégralement, SHA conservé ; effacer uniquement notre propre
            # répertoire temporaire créé ci-dessus, pour ne pas dépasser la borne mémoire de campagne.
            assert out.parent == a.scratch.resolve()
            shutil.rmtree(out)
        else:
            receipt["retained_outputs"] = str(out)
        save(dest/"receipt.json", receipt)
        records.append(receipt)
        if not receipt["pass"]:
            break
    summary = {"timestamp_utc": stamp(), "mode": "quality-only", "device": plan["expected_device"],
               "gate": plan["gate"], "arms_planned": len(arms), "arms_run": len(records),
               "arms_passed": sum(r["pass"] for r in records), "pass": len(arms)==len(records) and all(r["pass"] for r in records),
               "records": records}
    save(a.receipts/"summary.json", summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="records"}, indent=2))
    if not summary["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
