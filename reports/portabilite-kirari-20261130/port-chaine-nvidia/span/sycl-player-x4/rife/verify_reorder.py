#!/usr/bin/env python3
"""Vérifie les deux SSBO et le bloc push RIFE, puis produit une entrée Vulkan main."""
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_shader import rename_entry, require, verify_reflection  # noqa: E402


base = Path(sys.argv[1])
kind = sys.argv[2]
word_bits = int(sys.argv[3])
require(kind in ("copy", "depth") and word_bits in (16, 32), "spécialisation RIFE inconnue")
raw = base.with_suffix(".stripped.spv").read_bytes()
words = list(struct.unpack(f"<{len(raw)//4}I", raw))
new_words, entry, _ = rename_entry(words, f"launch_rife_{kind}")
require(entry.split(f"launch_rife_{kind}", maxsplit=1)[1].startswith("It" if word_bits == 16 else "Ij"),
        "type de stockage inattendu")
push_words = 29 if kind == "copy" else 13
verify_reflection(base.with_suffix(".reflect.csv"), entry, buffers=2, push_words=push_words)
shader = struct.pack(f"<{len(new_words)}I", *new_words)
path = base.with_suffix(".spv")
path.write_bytes(shader)
assembly = subprocess.check_output(["spirv-dis", path], text=True)
capabilities = re.findall(r"^\s*OpCapability (\S+)$", assembly, re.MULTILINE)
expected = ["Shader", "Int64"] + (["Int16"] if word_bits == 16 else [])
require(capabilities == expected and "OpMemoryModel Logical GLSL450" in assembly,
        f"capacités Vulkan inattendues : {capabilities!r}")
require(re.search(r"OpExecutionMode %\w+ LocalSize 256 1 1", assembly),
        "groupe de travail RIFE inattendu")
require(re.search(rf"OpDecorate %_runtimearr_\w+ ArrayStride {word_bits//8}\b", assembly),
        "pas de stockage RIFE inattendu")
print(json.dumps({"operator": kind, "word_bits": word_bits, "push_words": push_words,
                  "descriptors": 2, "shader_sha256": hashlib.sha256(shader).hexdigest(),
                  "source_entry": entry, "entry": "main"}))
