#!/usr/bin/env python3
"""Extrait le port AdaptiveCpp de la sortie SYCLomatic, sans réécrire le noyau."""
from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / 'generated-v2/convolution.dp.cpp').read_text()
assert source.count('#include <dpct/dpct.hpp>\n') == 1
assert source.count('dpct::queue_ptr') == 1
adapted = source.replace('#include <dpct/dpct.hpp>\n', '').replace('dpct::queue_ptr', 'sycl::queue*')
assert 'dpct::' not in adapted
(root / 'convolution.acpp.cpp').write_text(adapted)
