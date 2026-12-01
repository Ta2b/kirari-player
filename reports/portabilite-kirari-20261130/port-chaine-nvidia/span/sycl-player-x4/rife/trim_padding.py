#!/usr/bin/env python3
"""Retire les quatre octets de padding inutilisés des arguments LLVM du noyau."""
import re
import sys
from pathlib import Path


source, output = map(Path, sys.argv[1:3])
text = source.read_text()
match, = re.finditer(r"^define spir_kernel void @[^\n]+?\((.*)\) local_unnamed_addr .*?{$", text, re.MULTILINE)
args = match[1].split(", ")
if len(sys.argv) == 5:
    buffers, push_words = map(int, sys.argv[3:])
else:
    buffers = 2
    push_words = 29 if "launch_rife_copy" in match[0] else 13
if len(args) != buffers + push_words + 4 or (
        len([a for a in args[buffers:-4] if re.fullmatch(r"i32 %\w+", a)]) != push_words):
    raise ValueError(f"signature inattendue : {match[0]}")
for pad in args[-4:]:
    name = re.fullmatch(r"i8 (%\w+)", pad)
    if not name or len(re.findall(rf"(?<!\w){re.escape(name[1])}\b", text)) != 1:
        raise ValueError(f"octet absent ou réellement utilisé : {pad}")
clean = text[:match.start(1)] + ", ".join(args[:-4]) + text[match.end(1):]
output.write_text(clean)
