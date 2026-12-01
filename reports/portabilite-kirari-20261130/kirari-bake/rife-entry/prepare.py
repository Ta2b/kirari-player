#!/usr/bin/env python3
"""Vérifie les deux variantes de l'entrée RIFE 4.25 dans l'inventaire CUDA."""

import argparse
import json
from pathlib import Path


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def inspect_entry(inventory):
    expected = {"0": False, "1": False, "2": True, "4": True, "5": True, "6": True}
    captures = inventory["cuda_captures"]
    require(captures.keys() == expected.keys(), "captures RIFE différentes")
    b0 = inventory["onnx_and_vulkan"]["B0"]
    require(b0["source_io"][0] == ["FLOAT16", [1, 15, 136, 240]] and
            b0["replay_io"][0] == ["FLOAT", [1, 15, 136, 240]], "frontière B0 différente")
    verified = []
    for index, packed in expected.items():
        capture = captures[index]
        require(capture["first_block"] == 0, f"capture {index} sans bloc 0")
        entry, = (stage for stage in capture["ranges"] if stage["stage"] == "entry")
        block, = (stage for stage in capture["ranges"] if stage["stage"] == "B0")
        launch, = (node for node in capture["launches"] if node["id"] == entry["begin"])
        first_b0, = (node for node in capture["launches"] if node["id"] == block["begin"])
        variant = str(packed).lower()
        symbol = ("void kirari::gpu::cuda::(anonymous namespace)::fused_entry"
                  f"<{variant}>(kirari::gpu::cuda::FusedEntryParams)")
        require(entry["end"] == entry["begin"] + 1 and block["begin"] == entry["end"] and
                launch["symbol"] == symbol and launch["grid"] == [8, 17, 1] and
                launch["block"] == [32, 8, 1] and launch["shared_bytes"] == 0,
                f"lancement CUDA {index} différent")
        require("f16_nhwckrsc_nhwc" in first_b0["symbol"], f"consommateur B0 {index} différent")
        verified.append({"capture": int(index), "entry": launch["id"], "encode_hwc4": packed,
                         "first_b0": first_b0["id"]})
    return {"input_hw": [1088, 1920], "output_hw": [136, 240], "reduce": 8,
            "output_hwc16": "déduit du consommateur B0 NHWC, aucun argument CUDA archivé",
            "captures": verified}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect_entry(json.loads(args.inventory.read_text())), indent=2, ensure_ascii=False))
