#!/usr/bin/env python3
"""Vérifie l'ABI émise par clspv et adapte le nom d'entrée attendu par Kirari."""
import csv
import json
import struct
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_reflection(path, expected_entry, buffers=8, push_words=2):
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream))
    require(rows[0] == ["kernel_decl", expected_entry], "déclaration clspv inattendue")
    arguments = []
    for row in rows[1:]:
        require(row[:3] == ["kernel", expected_entry, "arg"] and len(row) % 2 == 0,
                f"ligne de réflexion inattendue : {row!r}")
        arguments.append(dict(zip(row[4::2], row[5::2], strict=True)))
    arguments.sort(key=lambda argument: int(argument["argOrdinal"]))
    expected = [
        {"argOrdinal": str(binding), "descriptorSet": "0", "binding": str(binding),
         "offset": "0", "argKind": "buffer"}
        for binding in range(buffers)
    ] + [
        {"argOrdinal": str(buffers + word), "offset": str(word * 4),
         "argKind": "pod_pushconstant", "argSize": "4"}
        for word in range(push_words)
    ]
    require(arguments == expected, f"ABI différente du rejeu Vulkan : {arguments!r}")
    return arguments


def rename_entry(words, launcher="launch_span_replay"):
    require(words[0] == 0x07230203, "en-tête SPIR-V invalide")
    i = 5
    entry_id = None
    original = replacement = None
    while i < len(words):
        count, opcode = words[i] >> 16, words[i] & 0xFFFF
        require(count and i + count <= len(words), "instruction SPIR-V tronquée")
        if opcode == 15:  # OpEntryPoint
            require(entry_id is None and words[i+1] == 5, "une unique entrée GLCompute est requise")
            entry_id = words[i+2]
            before = i
            encoded = struct.pack(f"<{count-3}I", *words[i+3:i+count])
            end = encoded.index(b"\0")
            entry = encoded[:end].decode("ascii")
            require(entry.startswith("_Z18__acpp_sscp_kernel") and launcher in entry,
                    f"entrée AdaptiveCpp inattendue : {entry!r}")
            old_name_words = (end + 4) // 4
            main_name = struct.unpack("<2I", b"main\0\0\0\0")
            suffix = words[i+3+old_name_words:i+count]
            original = words[i:i+count]
            replacement = [((3 + len(main_name) + len(suffix)) << 16) | opcode,
                           words[i+1], entry_id, *main_name, *suffix]
        i += count
    require(entry_id is not None, "entrée SPIR-V introuvable")
    end = before + len(original)
    renamed = [*words[:before], *replacement, *words[end:]]
    require([*renamed[:before], *original, *renamed[before+len(replacement):]] == words,
            "le renommage modifie un autre mot SPIR-V")
    return renamed, entry, entry_id


if __name__ == "__main__":
    out = Path(sys.argv[1])
    raw = (out / "span_replay.stripped.spv").read_bytes()
    words = list(struct.unpack(f"<{len(raw)//4}I", raw))
    new_words, entry, entry_id = rename_entry(words)
    args = verify_reflection(out / "span_replay.reflection.csv", entry)
    (out / "span_replay.spv").write_bytes(struct.pack(f"<{len(new_words)}I", *new_words))
    print(json.dumps({"old_entry": entry, "entry": "main", "entry_id": entry_id,
                      "bindings": args, "reverse_exact": True}, indent=2))
