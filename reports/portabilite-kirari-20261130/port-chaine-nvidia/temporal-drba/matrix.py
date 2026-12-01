#!/usr/bin/env python3
"""Relie chaque invocation exacte aux preuves de conversion et aux méthodes ouvertes."""
from __future__ import annotations

import collections
import csv
import json

from prepare import HERE, digest


def read(name):
    return json.loads((HERE / (name + "-receipt.json")).read_text())


def iree_state(receipt, key):
    piece = receipt["pieces"].get(key)
    if piece is None:
        return "non tenté"
    if piece["import_exit"] != 0:
        return "échec import"
    if piece["compile_exit"] != 0:
        return "échec compilation"
    return "compilé"


def main():
    isolated = read("per-conv")
    default, inferred, no_mma, encoder = (read(name) for name in [
        "iree", "iree-inferred", "iree-inferred-no-mma", "iree-inferred-no-mma-split-encoder-resize",
    ])
    with (HERE / "conv-inventory.tsv").open() as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    assert set(isolated["rows"]) == {row["id"] for row in rows}
    statuses = []
    for row in rows:
        key = f'{row["model"]}/{row["stage"]}'
        per_conv = isolated["rows"][row["id"]]
        slang = isolated["slang_signatures"][per_conv["slang_signature"]]
        statuses.append({
            "id": row["id"],
            "kirari_direct": "importé" if per_conv["kirari_import"]["direct"] else "échec import",
            "kirari_coop": "importé" if per_conv["kirari_import"]["cooperative"] else "échec import",
            "slang_référence": "SPIR-V validé" if slang["compile_exit"] == slang["validation_exit"] == 0
            else "échec compile/validation",
            "iree_exact": iree_state(default, key),
            "iree_shapes": iree_state(inferred, key),
            "iree_no_mma": iree_state(no_mma, key),
            "iree_no_mma_encodeur_coupé": iree_state(encoder, key),
            "TVM Vulkan": "outillage sans cible Vulkan",
            **dict.fromkeys([
                "NCNN/pnnx", "MNN", "Burn/WGPU", "TVM CUDA", "MLIR GPU manuel",
                "Slang RHI", "CubeCL", "CUDA Graph recette neutre",
                "Polygeist CUDA→MLIR", "DPC++/SYCLomatic",
                "AdaptiveCpp PCUDA Vulkan", "Triton Vulkan", "CrossTL", "HIP/rocWMMA",
                "Arm ML SDK/VGF", "LuisaCompute",
            ], "non tenté"),
        })
    output = HERE / "conv-methods.tsv"
    with output.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=statuses[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(statuses)
    bins = {key: dict(collections.Counter(row[key] for row in statuses)) for key in statuses[0] if key != "id"}
    combined = sum(row["iree_no_mma"] == "compilé" or row["iree_no_mma_encodeur_coupé"] == "compilé"
                   for row in statuses)
    summary = {"gpu_executed": False, "rows": len(statuses), "iree_combined_convolutions_compiled": combined,
               "columns": bins, "tsv_sha256": digest(output)}
    (HERE / "conv-methods-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print("Matrice", len(statuses), "×", len(bins), "modalités. IREE couverture cumulée", combined)


if __name__ == "__main__":
    main()
