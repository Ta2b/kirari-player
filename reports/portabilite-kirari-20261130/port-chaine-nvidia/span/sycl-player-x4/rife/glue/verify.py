#!/usr/bin/env python3
"""Contrôle l'interface des cinq colles clspv et sélectionne l'entrée Vulkan main."""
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
    "cast": ([0, 1], 1, [256, 1, 1]),
    "entry": ([0, 1, 2], 5, [16, 16, 1]),
    "early": (list(range(7)), 20, [16, 8, 1]),
    "late": (list(range(7)), 20, [16, 8, 1]),
    "finish": ([1, 2, 3, 4], 4, [16, 16, 1]),
}
variant, op = Path(sys.argv[1]), sys.argv[2]
bindings, push_words, local = KERNELS[op]
stripped = variant.with_suffix(".stripped.spv").read_bytes()
words = list(struct.unpack(f"<{len(stripped)//4}I", stripped))
out, entry, _ = rename_entry(words, f"launch_{op}")
verify_reflection(variant.with_suffix(".reflect.csv"), entry, len(bindings), push_words)
blob = struct.pack(f"<{len(out)}I", *out)
path = variant.with_suffix(".spv")
path.write_bytes(blob)
assembly = subprocess.check_output(["spirv-dis", path], text=True)
require("OpMemoryModel Logical GLSL450" in assembly and "PhysicalStorageBuffer" not in assembly,
        "les ressources du noyau doivent utiliser des liaisons logiques")
extent = " ".join(map(str, local))
require(re.search(rf"OpExecutionMode %\w+ LocalSize {extent}", assembly),
        "groupe de travail inattendu")
capabilities = re.findall(r"^\s*OpCapability (\S+)$", assembly, re.MULTILINE)
print(json.dumps({"operator": op, "shader_sha256": hashlib.sha256(blob).hexdigest(),
                  "source_binding_indices": bindings, "push_words": push_words, "local_size": local,
                  "capabilities": capabilities, "entry": "main"}))
