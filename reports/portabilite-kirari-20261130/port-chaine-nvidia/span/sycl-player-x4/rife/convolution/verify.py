#!/usr/bin/env python3
"""Vérifie l'ABI des convolutions clspv et normalise leur entrée Vulkan."""
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from verify_shader import rename_entry, require, verify_reflection  # noqa: E402


KERNELS = {
    "conv32": (5, 28, 64),
    "conv16": (4, 28, 64),
    "matrix16": (5, 28, 64),
    "reduce32": (4, 14, 256),
}
variant, op = Path(sys.argv[1]), sys.argv[2]
buffers, push_words, local = KERNELS[op]
stripped = variant.with_suffix(".stripped.spv").read_bytes()
words = list(struct.unpack(f"<{len(stripped)//4}I", stripped))
out, entry, _ = rename_entry(words, f"launch_{op}")
verify_reflection(variant.with_suffix(".reflect.csv"), entry, buffers, push_words)
blob = struct.pack(f"<{len(out)}I", *out)
path = variant.with_suffix(".spv")
path.write_bytes(blob)
assembly = subprocess.check_output(["spirv-dis", path], text=True)
require("OpMemoryModel Logical GLSL450" in assembly and "PhysicalStorageBuffer" not in assembly,
        "les ressources du noyau doivent utiliser des liaisons logiques")
require(re.search(rf"OpExecutionMode %\w+ LocalSize {local} 1 1", assembly),
        "groupe de travail inattendu")
capabilities = re.findall(r"^\s*OpCapability (\S+)$", assembly, re.MULTILINE)
expected = ["Shader", "Int64"] + (["Int16"] if op in {"conv16", "matrix16"} else [])
require(capabilities == expected, f"capacités Vulkan inattendues : {capabilities!r}")
print(json.dumps({"operator": op, "shader_sha256": hashlib.sha256(blob).hexdigest(),
                  "descriptor_count": buffers, "push_words": push_words, "local_size": [local, 1, 1],
                  "capabilities": capabilities, "entry": "main"}))
