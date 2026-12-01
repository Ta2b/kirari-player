"""Contrôle statique ciblé ; refuse le candidat avant toute mesure en cas d'échec."""
from collections import Counter
from pathlib import Path
import re
import sys

sass, log = (Path(p).read_text() for p in sys.argv[1:3])
functions = {}
for part in re.split(r"\bFunction\s*:\s*", sass)[1:]:
    name, _, body = part.partition("\n")
    if "convolution_rows" in name:
        key = "B"
    elif "vertical11convolution" in name:
        key = "A"
    else:
        continue
    assert key not in functions
    opcodes = re.findall(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?P\w+\s+)?([A-Z][A-Z0-9_.]+)\b", body)
    assert opcodes, name
    functions[key] = (name.strip(), opcodes)

assert functions.keys() == {"A", "B"}, functions.keys()
counts = {}
valid = True
for key in ("A", "B"):
    name, seq = functions[key]
    counters = Counter(op.split('.')[0] for op in seq)
    counts[key] = counters
    block = log.split("Function properties for " + name, 1)[1].split("Compiling entry function", 1)[0]
    props = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", block)
    regs = re.search(r"Used (\d+) registers", block)
    assert props and regs, block
    register_count = int(regs.group(1))
    valid &= register_count <= 168 and all(int(v) == 0 for v in props.groups())
    # 3 CTA : 128 fils x 168 registres (allocation à l'échelle du warp), 29 376 octets partagés.
    print(f"{key}: {register_count} registres; stack/spill stores/loads={props.groups()}")
    print(f"{key}: " + ', '.join(f"{k}={counters[k]}" for k in ("HMMA", "LDSM", "LDG", "LDGSTS", "BAR")))
    schedule = [(i, op) for i, op in enumerate(seq) if op.startswith(("LDSM", "HMMA", "LDG."))]
    first = next(i for i, (_, op) in enumerate(schedule) if op.startswith("LDSM"))
    print(f"{key}: premiers 32 LDSM/HMMA/LDG depuis la contraction: {schedule[first:first+32]}")

for key in ("HMMA", "LDSM", "LDG"):
    valid &= counts["A"][key] == counts["B"][key] > 0
# LDGSTS (cp.async) est émis si le chargement halo le requiert; égalité obligatoire, usage optionnel.
valid &= counts["A"]["LDGSTS"] == counts["B"]["LDGSTS"]
selected = lambda seq: tuple(op for op in seq if op.startswith(("HMMA", "LDSM", "LDG.")))
identical = selected(functions["A"][1]) == selected(functions["B"][1])
print(f"Ordonnancement des LDSM/HMMA/LDG identique: {identical}")
valid &= not identical
print("Contrôle statique:", "GO" if valid else "STOP")
sys.exit(0 if valid else 1)
