#!/usr/bin/env python3
"""Spécialisation des formes ONNX Expand pour le shader de copie diffusée."""

import math
import struct


def plan_expand(source, requested):
    """Construit une vue contiguë de rang au plus cinq, avec une dispatch vide si nécessaire."""
    if max(len(source), len(requested)) > 5 or any(
        not isinstance(d, int) or not 0 <= d < 2**31 for d in (*source, *requested)
    ):
        raise ValueError('Forme Expand hors du contrat Vulkan')
    input_dims = (1,) * (5 - len(source)) + tuple(source)
    target_dims = (1,) * (5 - len(requested)) + tuple(requested)
    output_dims = []
    strides = []
    for axis, (a, b) in enumerate(zip(input_dims, target_dims, strict=True)):
        if a != b and a != 1 and b != 1:
            raise ValueError('Formes Expand incompatibles')
        output_dims.append(b if a == 1 else a)
        strides.append(0 if a == 1 else math.prod(input_dims[axis + 1:]))
    count = math.prod(output_dims)
    rank = max(len(source), len(requested))
    dims = tuple(output_dims[5 - rank:])
    if count == 0:
        return dims, b'', (0, 0, 0)
    if count >= 2**31:
        raise ValueError('Tenseur Expand trop grand pour cette indexation')
    groups = (count + 127) // 128
    gx = min(groups, 65535)
    return dims, struct.pack('<11I', count, *output_dims, *strides), (gx, (groups + gx - 1) // gx, 1)
