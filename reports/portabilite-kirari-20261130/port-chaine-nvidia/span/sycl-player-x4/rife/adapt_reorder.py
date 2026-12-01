#!/usr/bin/env python3
"""Réduit les dépendances DPCT du lanceur à la bibliothèque SYCL."""
from pathlib import Path
import sys


source, output = map(Path, sys.argv[1:])
text = source.read_text()
kernel_end = text.index("void launch_rife_copy(")
kernel = text[:kernel_end].replace("#include <dpct/dpct.hpp>\n", "")
edits = (
    ("#include <dpct/dpct.hpp>\n", "", 1),
    ("dpct::queue_ptr", "sycl::queue*", 6),
    ("const dpct::dim3 grid(gx, gy, 1);", "const sycl::range<3> grid(1, gy, gx);", 2),
)
for old, new, count in edits:
    if text.count(old) != count:
        raise ValueError(f"adaptation non strictement localisée pour {old!r}")
    text = text.replace(old, new)
if "dpct::" in text or not text.startswith(kernel):
    raise ValueError("adaptation inattendue du code calculé")
output.write_text(text)
