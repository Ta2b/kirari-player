#!/usr/bin/env python3
"""Consigne le shader validé et les données de son contrôle CPU."""
import hashlib
import json
import re
import sys
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


out, fixture = map(Path, sys.argv[1:])
asm = (out / "span_replay.spvasm").read_text()
require("OpMemoryModel Logical GLSL450" in asm and "PhysicalStorageBuffer" not in asm,
        "le shader doit utiliser des liaisons Vulkan logiques")
require(re.search(r'OpEntryPoint GLCompute %\w+ "main"', asm), "entrée Vulkan main absente")
require(re.search(r"OpExecutionMode %\w+ LocalSize 64 1 1", asm), "groupe de travail inattendu")
require("NonSemantic.ClspvReflection" not in asm, "les métadonnées de réflexion doivent être hors du shader")
require("OpExtInst" in asm and " Fma " in asm and " Tanh " in asm, "calcul FP32 attendu absent")
require(re.findall(r"^\s*OpCapability (\S+)$", asm, re.MULTILINE) == ["Shader", "Int64"],
        "capacités Vulkan inattendues")
proof = json.loads((out / "rename.log").read_text())
fixture_proof = json.loads((fixture / "fixture.json").read_text())
outputs = ("span_replay.acpp.cpp", "span_replay.backend.bc", "span_replay.reflection.csv",
           "span_replay.logical.spv", "span_replay.spv", "span_replay_gpu", "output.cpu.raw")
receipt = {
    "graph": "SPAN Balanced complet, rejeu de référence FP32 NCHW",
    "operators": ["conv", "relu", "gate", "concat_conv", "pixel_unshuffle", "copy", "conv_pixel_shuffle"],
    "source_sha256": digest(Path(__file__).parent / "input/span_replay.cu"),
    "syclomatic_output_sha256": digest(out / "generated/span_replay.dp.cpp"),
    "outputs_sha256": {name: digest(out / name) for name in outputs},
    "fixture": str(fixture),
    "fixture_sha256": digest(fixture / "fixture.json"),
    "model_sha256": fixture_proof["model_sha256"],
    "dispatches": fixture_proof["vulkan_dispatches"],
    "cpu_oracle": json.loads((out / "compare.log").read_text().splitlines()[-1]),
    "abi": {"addressing": "Logical", "set0_storage_bindings": 8, "push_bytes": 8,
            "push_fields": ["width", "height"], "local_size": [64, 1, 1],
            "device_feature": "shaderInt64", "entry_adapter": proof},
    "gpu_executed": False,
}
(out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
