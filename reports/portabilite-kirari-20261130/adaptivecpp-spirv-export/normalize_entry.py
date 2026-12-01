#!/usr/bin/env python3
"""Rename one GLCompute OpEntryPoint literal to main, preserving IDs/code/reflection."""
import hashlib
import json
from pathlib import Path
import struct
import sys

src, dst = map(Path, sys.argv[1:3])
reflect = sys.argv[3:] == ["--reflection-name"]
assert not sys.argv[3:] or reflect
raw = src.read_bytes()
assert len(raw) >= 20 and len(raw) % 4 == 0
words = list(struct.unpack(f"<{len(raw)//4}I", raw))
assert words[0] == 0x07230203
out = words[:5]
entry = None
changes = []
reflection_id = None
i = 5
while i < len(words):
    n, opcode = (words[i] >> 16), words[i] & 0xFFFF
    assert n and i+n <= len(words)
    ins = words[i:i+n]
    if opcode == 15:  # OpEntryPoint
        assert entry is None and ins[1] == 5  # GLCompute
        literal_bytes = struct.pack(f"<{n-3}I", *ins[3:])
        z = literal_bytes.index(b"\0")
        old = literal_bytes[:z].decode("ascii")
        assert old.startswith("_Z18__acpp_sscp_kernel") and "ndrange_parallel_forIZ11launch_pool" in old
        literal_word_count = (z+1+3)//4
        suffix = ins[3+literal_word_count:]
        new = [((3+2+len(suffix)) << 16) | opcode, *ins[1:3], *struct.unpack("<II", b"main\0\0\0\0"), *suffix]
        assert new[2] == ins[2] and new[5:] == suffix
        entry = (i, len(out), ins, new, old)
        changes.append((len(out), ins, new))
        out.extend(new)
    elif reflect and opcode == 7 and entry is not None:  # OpString, reflection Kernel name
        literal_bytes = struct.pack(f"<{n-2}I", *ins[2:])
        old_string = literal_bytes[:literal_bytes.index(b"\0")]
        if old_string == entry[4].encode("ascii"):
            assert reflection_id is None
            reflection_id = ins[1]
            new = [(4 << 16) | opcode, ins[1], *struct.unpack("<II", b"main\0\0\0\0")]
            changes.append((len(out), ins, new))
            out.extend(new)
        else:
            out.extend(ins)
    else:
        out.extend(ins)
    i += n
assert i == len(words) and entry is not None
i, j, orig, repl, old = entry
assert not reflect or reflection_id is not None
# Reinsert original instructions in reverse offset order: entire source must match.
reversed_words = out[:]
for j, orig_ins, new_ins in reversed(changes):
    reversed_words[j:j+len(new_ins)] = orig_ins
assert reversed_words == words
assert not dst.exists()
new_raw = struct.pack(f"<{len(out)}I", *out)
dst.write_bytes(new_raw)
print(json.dumps({
    "source_sha256": hashlib.sha256(raw).hexdigest(),
    "output_sha256": hashlib.sha256(new_raw).hexdigest(),
    "entry_id": orig[2], "old_entry": old, "new_entry": "main",
    "changed_instruction_count": len(changes), "old_word_count": len(orig), "new_word_count": len(repl),
    "reverse_exact": True, "reflection_ids_preserved": True, "reflection_name_id": reflection_id,
}, indent=2))
