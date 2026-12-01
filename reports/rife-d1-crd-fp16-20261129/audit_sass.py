"""Archive seulement les huit fonctions D1 FP16 pertinentes."""
from pathlib import Path
import re
import subprocess


HERE = Path(__file__).resolve().parent
OUT = HERE / "sass"
OUT.mkdir(exist_ok=True)
pattern = re.compile(r"glue_conv_kernelILi([34])ELi1ELi16ELNS2_3AccE0ELb1ELb([01])ELb0ELb0ELb([01])E")
seen = set()
for block in (HERE / "ptxas.log").read_text().split("ptxas info    : Compiling entry function ")[1:]:
    name = block.splitlines()[0].split("'")[1]
    match = pattern.search(name)
    if not match:
        continue
    k, packed, crd = match.groups()
    label = f"K{k}-{'HWC4' if packed == '1' else 'CHW'}-{'CRD' if crd == '1' else 'stock'}"
    if label in seen:
        raise RuntimeError(f"Noyau ambigu : {label}")
    seen.add(label)
    sass = subprocess.check_output(["/opt/cuda/bin/cuobjdump", "--dump-sass", "--function", name, str(HERE / "bridge.so")], text=True)
    (OUT / f"{label}.sass").write_text(sass)
    mm = re.findall(r"\bHMMA[^\s]*(?:\s|$)", sass)
    regs = re.search(r"Used (\d+) registers", block)[1]
    stack = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", block).groups()
    print(f"{label:15} regs={regs} stack/store/load={'/'.join(stack)} HMMA={len(mm)}")
    if not mm or any(v != "0" for v in stack):
        raise RuntimeError(f"Code inattendu : {label}")
if len(seen) != 8:
    raise RuntimeError(f"Huit fonctions attendues, {len(seen)} trouvées")
