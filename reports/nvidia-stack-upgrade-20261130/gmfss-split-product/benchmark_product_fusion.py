#!/usr/bin/env python3
"""ABBA de la fusion seule, plans exacts produit nonconv et monolithe 11.5 certifié."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("split_run", HERE.parent / "gmfss-ifnet-gridnet-split/run.py")
split = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split)
import precise_ifnet

PLAYER = split.UP / "gmfss-nonconv-reader-v1"
LOCAL_NAME = "aji-v3-95f1234617d66a1a88910743dd0601ad81fcc9eb6b1db1d04f372de335ad29df.engine"
LOCAL_SHA = "f7243a3ab34b17c7dc3789df97e61a7d0c70cb8f019266b56d9e28017f8e5b8e"
LOCAL = PLAYER / "profil/.cache/kirari/engines" / LOCAL_NAME
WHOLE_NAME = "aji-v3-a3f258d9b22face054bb4eb412404414d967c6d1a160e101b08c97517cab5c72.engine"
WHOLE = split.UP / "gmfss-signed-reader/profil/.cache/kirari/engines" / WHOLE_NAME
WHOLE_SHA = "139c63b23b9d87bd1d93e5994fd0a8240fab180bb8024df62cf7d70721b5f36a"
EXE = HERE / "benchmark-split-v3"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--local-authorized", action="store_true", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    split.require(out.parent == HERE and not out.exists(), "nouvelle sortie du banc attendue")
    split.attest(LOCAL, LOCAL_SHA, 228763620)
    split.attest(WHOLE, WHOLE_SHA, 30714628)
    split.attest(split.MODEL, split.MODEL_SHA, 26504467)
    split.attest(split.COMPARE, split.COMPARE_SHA)
    split.runtime_identity()
    fixture = split.baseline_fixture()
    split.validate_fixture(*fixture)
    out.mkdir()
    with split.gpu_lock(quiet=False), tempfile.TemporaryDirectory(prefix="kirari-gmfss-fusion-ABBA-", dir="/dev/shm") as ram:
        split.dump(out / "graphics-before.json", split.require_graphics_diagnostic())
        paths = {"whole": WHOLE, "split": LOCAL}
        hashes = {"whole": WHOLE_SHA, "split": LOCAL_SHA}
        # Chaque route passe l'oracle indépendant avant le moindre chrono.
        for route in ("whole", "split"):
            label = "verify-" + route
            output = Path(ram) / f"{label}.f16"
            report = out / f"{label}.json"
            split.run(out, label, [EXE, label, split.MODEL, paths[route], fixture[0], report, output],
                      seconds=90, exact_runtime=True)
            split.require(json.loads(report.read_text())["plan_sha"] == hashes[route], "plan différent")
            split.compare(out, label + "-compare", fixture, output)
        actual = out / "verify-split.layers.json"
        builder = Path(str(LOCAL) + ".layers.json")
        build_log = Path(str(LOCAL) + ".build.log")
        argv = shlex.split(next(line for line in build_log.read_text().splitlines() if line.startswith("&&&& RUNNING")).split(" # ", 1)[1])
        split.require("--noCompilationCache" in argv and not any(x.startswith("--timingCacheFile") for x in argv), "cache constructeur réutilisé")
        split.dump(out / "product-build.argv.json", argv)
        split.dump(out / "split-inspector.json", split.inspect_files(builder, actual))
        split.dump(out / "split-precision.json", precise_ifnet.inspect_precision(actual, "nonconv-f32", argv))
        results = []
        for i, route in enumerate(("whole", "split", "split", "whole")):
            label = f"{i+1}-{route}"
            output = Path(ram) / f"{label}.f16"
            report = out / f"{label}.json"
            split.run(out, label, [EXE, route, split.MODEL, paths[route], fixture[0], report, output],
                      seconds=60, exact_runtime=True)
            split.compare(out, label + "-compare", fixture, output)
            row = json.loads(report.read_text())
            split.require(row["plan_sha"] == hashes[route], "plan changé")
            results.append(row)
            print(label, row["median_ms"], row.get("ifnet_median_ms"), row.get("gridnet_median_ms"), flush=True)
        split.dump(out / "graphics-after.json", split.require_graphics_diagnostic())
        split.dump(out / "decision.json", {"quality_oracle_all_pass": True, "order": [x["route"] for x in results],
                                              "measurements": results, "scope": "diagnostic sous bureau actif"})


if __name__ == "__main__":
    main()
