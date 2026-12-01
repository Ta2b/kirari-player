#!/usr/bin/env python3
"""Compare le code machine hôte avant et après liaison, en neutralisant les relocations."""

import re
from pathlib import Path
import subprocess
import sys


def output(*argv):
    return subprocess.check_output(argv, text=True)


def symbols(path):
    return {name: (int(addr, 16), int(size, 16))
            for addr, size, name in re.findall(
                r"^([0-9a-f]+) ([0-9a-f]+) [tT] (\S+)$",
                output("nm", "-S", "--defined-only", path), re.M)}


def text_section(path):
    match = re.search(r"\] \.text\s+PROGBITS\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)",
                      output("readelf", "-SW", path))
    if not match:
        raise ValueError(f"{path}: section .text absente")
    address, offset, size = (int(field, 16) for field in match.groups())
    with Path(path).open("rb") as stream:
        stream.seek(offset)
        return address, stream.read(size)


def relocations(path):
    section = output("objdump", "-r", path).split("RELOCATION RECORDS FOR [.text]:\n", 1)[1]
    return [(int(offset, 16), kind) for offset, kind in
            re.findall(r"^([0-9a-f]+) (R_X86_64_\S+)", section.split("\n\n", 1)[0], re.M)]


def compare(obj, module):
    names = symbols(obj)
    linked = symbols(module)
    base, text = text_section(obj)
    linked_base, linked_text = text_section(module)
    for method in ("13dense_weights", "14packed_weights"):
        name, = [name for name in names if f"rife_native{method}" in name and not name.endswith(".cold")]
        address, size = names[name]
        dest, linked_size = linked[name]
        if size != linked_size:
            raise ValueError(f"{method}: taille de symbole différente")
        original = bytearray(text[address - base:address - base + size])
        final = bytearray(linked_text[dest - linked_base:dest - linked_base + size])
        ignored = 0
        for offset, kind in relocations(obj):
            if not address <= offset < address + size:
                continue
            if kind not in {"R_X86_64_PC32", "R_X86_64_PLT32"} or offset + 4 > address + size:
                raise ValueError(f"{method}: relocation inattendue {kind}")
            low = offset - address
            original[low:low + 4] = final[low:low + 4] = b"\0" * 4
            ignored += 4
        if original != final:
            raise ValueError(f"{method}: code machine différent hors relocations")
        print(f"{Path(module).parent.name}/{Path(module).name} {method} "
              f"code={size} compares={size - ignored} relocation_bytes={ignored} offset=0x{dest:x}")


if __name__ == "__main__":
    for module in sys.argv[2:]:
        compare(sys.argv[1], module)
