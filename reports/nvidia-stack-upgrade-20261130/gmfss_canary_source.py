#!/usr/bin/env python3
"""Deux paires de mouvement indépendantes, RGB planaire FP16, sans extrait externe."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROLES = ('pan-edges', 'occlusion')
HEIGHT, WIDTH = 1080, 1920


def pixels(role, instant, height=HEIGHT, width=WIDTH):
    if role not in ROLES or instant not in range(3) or min(height, width) < 32:
        raise ValueError('Rôle, instant ou taille hors protocole')
    yy = 8 * np.arange(height, dtype=np.int32)[:, None]
    xx = 8 * np.arange(width, dtype=np.int32)[None, :]
    result = np.zeros((3, height, width), dtype=np.int32)
    for oy in (2, 6):
        for ox in (2, 6):
            y, x = yy + oy, xx + ox
            if role == 'pan-edges':
                # Pan à 3,25 px/image ; diagonales subpixel devant des formes plus lentes.
                u = x + 26 * instant
                rail = ((u + y) % 64 < 9) | ((u - y) % 64 < 9)
                post = (u % 392 < 14) | (y % 208 < 8)
                band = (u // 96 + y // 112) % 4
                body = ((x - width * 4 - 7 * instant) ** 2 +
                        2 * (y - height * 4) ** 2 < (min(width, height) * 2) ** 2)
                result[0] += np.where(body, 735, 95 + 36 * band + 420 * rail + 70 * post)
                result[1] += np.where(body, 302, 130 + 31 * band + 350 * rail + 70 * post)
                result[2] += np.where(body, 458, 205 + 24 * band + 295 * rail + 70 * post)
            else:
                # Objet opaque mobile ; l'arrière-plan immobile est révélé à la limite.
                patch = (x // 64 + 2 * (y // 56)) % 4
                wire = ((x + 3 * y) % 105 < 8) | (y % 91 < 7)
                left = width * 2 + instant * (width // 3)
                box = (x >= left) & (x < left + 2 * width) & (y >= 2 * height) & (y < 6 * height)
                detail = (x - left + y // 2) % 112 < 23
                result[0] += np.where(box, 430 + 470 * detail, 92 + 96 * patch + 210 * wire)
                result[1] += np.where(box, 225 + 288 * detail, 148 + 73 * patch + 247 * wire)
                result[2] += np.where(box, 130 + 255 * detail, 196 + 106 * patch + 190 * wire)
    # Division par une puissance de deux ; conversion unique vers le flux FP16 little-endian.
    return (result.astype(np.float32) * np.float32(1 / 4096)).astype('<f2', order='C')


def write_triplet(out, role, height=HEIGHT, width=WIDTH):
    out.mkdir()
    frames = []
    for instant, symbol in enumerate(('A', 'B', 'C')):
        picture = pixels(role, instant, height, width)
        path = out / f'{symbol}.f16'
        picture.tofile(path)
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        frames.append({'file': path.name, 'instant': instant, 'bytes': path.stat().st_size, 'sha256': digest})
    record = {'recipe': 'kirari-gmfss-canary-rgb-v1', 'role': role, 'dtype': '<f2',
              'shape': [1, 3, height, width], 'frames': frames}
    (out / 'source.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('role', choices=ROLES)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    print(json.dumps(write_triplet(args.out, args.role), indent=2))
