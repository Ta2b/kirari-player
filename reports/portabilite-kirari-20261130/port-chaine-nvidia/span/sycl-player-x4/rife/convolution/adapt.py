#!/usr/bin/env python3
"""Remplace seulement l'adaptation DPCT du lanceur, en conservant le calcul traduit."""
from pathlib import Path
import sys


source, output = map(Path, sys.argv[1:])
text = source.read_text()
kernel_end = text.index("void launch_conv32(")
kernel = text[:kernel_end].replace("#include <dpct/dpct.hpp>\n", "")
edits = (
    ("#include <dpct/dpct.hpp>\n", "", 1),
    ("dpct::queue_ptr", "sycl::queue*", 4),
    ("const dpct::dim3 grid((p.output.width + 63) / 64, p.output.height, p.output.channels * p.split);",
     "const sycl::range<3> grid(p.output.channels * p.split, p.output.height, (p.output.width + 63) / 64);", 1),
    ("const dpct::dim3 grid((p.output.width + 63) / 64, p.output.height, p.output.channels);",
     "const sycl::range<3> grid(p.output.channels, p.output.height, (p.output.width + 63) / 64);", 2),
    ("const dpct::dim3 grid(gx, gy, 1);", "const sycl::range<3> grid(1, gy, gx);", 1),
)
for old, new, count in edits:
    if text.count(old) != count:
        raise ValueError(f"adaptation non strictement localisée pour {old!r}")
    text = text.replace(old, new)
if not text.startswith(kernel) or "dpct::" in text:
    raise ValueError("adaptation inattendue du code calculé")
output.write_text(text)
