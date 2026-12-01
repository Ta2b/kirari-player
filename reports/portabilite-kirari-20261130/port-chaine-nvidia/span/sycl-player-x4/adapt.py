#!/usr/bin/env python3
"""Remplace les trois dépendances du lanceur SYCLomatic par leur équivalent SYCL."""
import sys
from pathlib import Path


source, output = map(Path, sys.argv[1:])
text = source.read_text()
kernel_end = text.index("void launch_span_replay(")
original_kernel = text[:kernel_end].replace("#include <dpct/dpct.hpp>\n", "")
edits = {
    "#include <dpct/dpct.hpp>\n": "",
    "dpct::queue_ptr": "sycl::queue*",
    "const dpct::dim3 grid(groups_x, groups_y, 1);": "const sycl::range<3> grid(1, groups_y, groups_x);",
}
for old, new in edits.items():
    if text.count(old) != 1:
        raise ValueError(f"adaptation non strictement localisée pour {old!r}")
    text = text.replace(old, new)
if "dpct::" in text or not text.startswith(original_kernel):
    raise ValueError("adaptation inattendue du code calculé")
output.write_text(text)
