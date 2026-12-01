#!/usr/bin/env python3
"""Vérifie les preuves de conversion et produit une cellule par invocation et technologie."""

import argparse
import collections
import json
from pathlib import Path

from convert import HERE, ROOT, run, sha


def fnv1a(binary):
    value = 0xCBF29CE484222325
    for byte in binary:
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def receipt(path, digest):
    data = json.loads(path.read_text())
    if data["source_inventory_sha256"] != digest:
        raise ValueError(f"Reçu issu d'un autre inventaire : {path}")
    return data


def validate_shaders(receipts, spv_dir, scratch):
    checked = {}
    for data in receipts:
        for item in data["rows"].values():
            for mode in item["kirari_glsl"].values():
                for shader, fingerprint in mode.get("spirv", {}).items():
                    if shader in checked and checked[shader]["fnv1a"] != fingerprint:
                        raise ValueError(f"Empreinte embarquée contradictoire : {shader}")
                    if shader in checked:
                        continue
                    path = spv_dir / f"{shader}.spv"
                    if fnv1a(path.read_bytes()) != fingerprint:
                        raise ValueError(f"SPIR-V compilé différent du module embarqué : {shader}")
                    log = scratch / f"{shader}.spirv-val.log"
                    rc, _ = run(["spirv-val", "--target-env", "vulkan1.2", path], log)
                    if rc:
                        raise ValueError(f"SPIR-V Vulkan refusé : {log}")
                    checked[shader] = {"fnv1a": fingerprint, "sha256": sha(path), "spirv_validation_exit": rc,
                                       "log": str(log)}
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("import", "lower", "packed", "iree", "iree-retry", "iree-full", "slang", "spirv", "scratch"):
        parser.add_argument("--" + label, type=Path, required=label != "iree-full")
    args = vars(parser.parse_args())
    manifest_path = HERE / "convolutions.json"
    manifest = json.loads(manifest_path.read_text())
    digest = sha(manifest_path)
    keys = ["import", "lower", "packed", "iree", "iree_retry", "slang"]
    if args["iree_full"]:
        keys.append("iree_full")
    data = {key: receipt(args[key], digest) for key in keys}
    scratch = args["scratch"].resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    checked = validate_shaders([data["lower"], data["packed"]], args["spirv"], scratch)
    status = {name: collections.Counter() for name in manifest["route_table"]}
    rows = {}
    for graph in manifest["graphs"].values():
        for row in graph["conv"]:
            name = row["id"]
            imported, lowered, packed, iree, slang = (data[key]["rows"][name] for key in keys[:4] + ["slang"])
            retry = data["iree_retry"]["rows"].get(name)
            inputs = [imported, lowered, packed, iree] + ([retry] if retry else [])
            if len({item["onnx_sha256"] for item in inputs}) != 1:
                raise ValueError(f"Les routes ne comparent pas la même convolution : {name}")
            cells = dict.fromkeys(manifest["route_table"], "non_tente")
            modes = lowered["kirari_glsl"]
            cells["kirari_glsl"] = "abaisse_spirv_valide" if all(
                mode["prepared"] and mode.get("spirv") for mode in modes.values()) else "refuse"
            iree_result = iree["iree"]
            no_mma = retry["iree"].get("without_mma", {}) if retry else {}
            cells["iree"] = ("compile_vulkan_ada" if iree_result["compile_exit"] == 0 else
                             "compile_vulkan_ada_sans_mma" if no_mma.get("compile_exit") == 0 else "refuse")
            shader = data["slang"]["signatures"][slang["signature"]]
            cells["slang"] = "signature_spirv_valide" if shader["spirv_validation_exit"] == 0 else "refuse"
            for tech, verdict in cells.items():
                status[tech][verdict] += 1
            names = list(packed["kirari_glsl"]["cooperative"].get("spirv", {}))
            rows[name] = {"source_onnx_sha256": imported["onnx_sha256"], "cells": cells,
                          "kirari_direct_shaders": list(modes["direct"].get("spirv", {})),
                          "kirari_matrix_target_shaders": list(modes["cooperative"].get("spirv", {})),
                          "kirari_packed_shaders": names,
                          "kirari_packed_coopmat": any("coopmat" in key for key in names),
                          "slang_signature": slang["signature"],
                          "iree_default_refusal": (iree_result["refusal"].split(" error: ", 1)[-1]
                                                   if "refusal" in iree_result else None),
                          "iree_vmfb_sha256": iree_result["vmfb_sha256"] or no_mma.get("vmfb_sha256")}
    result = {"scope": "Convolutions ONNX isolées avec poids exacts; Slang par signature. Aucun dispatch comparatif.",
              "source_inventory_sha256": digest,
              "receipts": {key: {"path": str(args[key].resolve().relative_to(ROOT)), "sha256": sha(args[key])}
                           for key in keys},
              "status": status, "vulkan_spirv": checked,
              "whole_graphs": {"kirari_glsl": data["import"]["graphs"],
                               "iree": data.get("iree_full", {}).get("graphs", {})},
              "rows": rows}
    (HERE / "conversion-matrix.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(rows)} lignes, {len(checked)} SPIR-V Kirari validés, "
          f"{sum(r['kirari_packed_coopmat'] for r in rows.values())} noyaux coopmat sur entrées NHWC16")
    for tech in ("kirari_glsl", "iree", "slang"):
        print(tech, dict(status[tech]))


if __name__ == "__main__":
    main()
