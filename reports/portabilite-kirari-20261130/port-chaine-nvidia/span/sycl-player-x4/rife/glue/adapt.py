#!/usr/bin/env python3
"""Remplace les types de lanceur DPCT en conservant le code de calcul SYCL émis."""
from pathlib import Path
import sys


source, output = map(Path, sys.argv[1:])
text = source.read_text()
kernel_end = text.index("void launch_cast(")
kernel = text[:kernel_end].replace("#include <dpct/dpct.hpp>\n", "")
edits = (
    ("#include <dpct/dpct.hpp>\n", "", 1),
    ("dpct::queue_ptr", "sycl::queue*", 5),
    ("const dpct::dim3 grid((p.out_width + 15) / 16, (p.out_height + 15) / 16, 1);",
     "const sycl::range<3> grid(1, (p.out_height + 15) / 16, (p.out_width + 15) / 16);", 1),
    ("const dpct::dim3 grid((p.out_width + 15) / 16, (p.out_height + 7) / 8, 1);",
     "const sycl::range<3> grid(1, (p.out_height + 7) / 8, (p.out_width + 15) / 16);", 2),
    ("const dpct::dim3 grid((p.width + 15) / 16, (p.height + 15) / 16, 1);",
     "const sycl::range<3> grid(1, (p.height + 15) / 16, (p.width + 15) / 16);", 1),
)
for old, new, count in edits:
    if text.count(old) != count:
        raise ValueError(f"adaptation non strictement localisée pour {old!r}")
    text = text.replace(old, new)
if not text.startswith(kernel) or "dpct::" in text:
    raise ValueError("adaptation inattendue du code calculé")
output.write_text(text)
