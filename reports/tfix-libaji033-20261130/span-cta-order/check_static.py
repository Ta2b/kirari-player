"""Garde SM89 : pas de changement de classe de ressources ni de contraction."""
from collections import Counter
from pathlib import Path
import re
import sys

NAMES = {"A": "vertical11convolutionI", "B": "vertical19convolution_reverseI"}
TRACK = ("HMMA", "LDSM", "LDG", "LDGSTS", "BAR")


def check(ptxas, sass):
    chunks = re.split(r"\bFunction\s*:\s*", sass)[1:]
    counts = {}
    for arm, marker in NAMES.items():
        parts = [part for part in chunks if marker in part.splitlines()[0]]
        if len(parts) != 1:
            raise ValueError(f"symbole CUDA {arm} non unique : {len(parts)}")
        name, _, body = parts[0].partition("\n")
        name = name.strip()
        if f"Compiling entry function '{name}' for 'sm_89'" not in ptxas:
            raise ValueError(f"SM89 ptxas non prouvé ({arm})")
        _, found, props = ptxas.partition("Function properties for " + name)
        props = props.split("Compiling entry function", 1)[0]
        mem = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", props)
        regs = re.search(r"Used (\d+) registers", props)
        if not found or not mem or not regs:
            raise ValueError(f"ressources ptxas absentes ({arm})")
        n = int(regs[1])
        if n > 168 or any(int(s) != 0 for s in mem.groups()):
            raise ValueError(f"ressources hors porte {arm} : regs={n}, stack/spills={mem.groups()}")
        opcodes = re.findall(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?P\w+\s+)?([A-Z][A-Z0-9_.]+)\b", body)
        counter = Counter(op.split('.')[0] for op in opcodes)
        counts[arm] = {op: counter[op] for op in TRACK}
        print(f"{arm} sm_89 : regs={n}, stack/spills={mem.groups()}, {counts[arm]}")
    if min(counts["A"].values()) == 0 or counts["A"] != counts["B"]:
        raise ValueError("comptes SASS divergents ou opcode attendu absent")
    print("Contrôle statique : GO")


if __name__ == "__main__":
    check(Path(sys.argv[1]).read_text(), sys.stdin.read())
