#!/usr/bin/env python3
"""Finite binary16 edge fixture for the translated real 2x2 pool; CPU only."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    assert len(sys.argv) == 2
    out = Path(sys.argv[1])
    assert not out.exists()
    w, h = 257, 89
    n = 3 * w * h
    bits = np.arange(65536, dtype=np.uint16)
    finite = bits[((bits >> 10) & 31) != 31]
    assert finite.size == 63488 and n > finite.size
    q = np.empty((n, 4), dtype=np.uint16)
    q[:finite.size, :] = finite[:, None]
    rng = np.random.default_rng(20261130)
    q[finite.size:, :] = rng.choice(finite, size=(n - finite.size, 4), replace=True)
    v = q.view(np.float16).astype(np.float32)
    # Match the source's FP32 association and round only once to binary16.
    expected = (((v[:, 0] + v[:, 1]) + v[:, 2]) + v[:, 3]) * np.float32(0.25)
    assert np.isfinite(expected).all()
    ref = expected.astype(np.float16).view(np.uint16)
    assert np.array_equal(ref[:finite.size], finite), 'identity exercise of all finite half codes'
    rgb = np.empty((3, 2 * h, 2 * w), dtype=np.uint16)
    q = q.reshape(3, h, w, 4)
    for i, (y, x) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        rgb[:, y::2, x::2] = q[:, :, :, i]
    out.mkdir()
    np.array([w, h, 0, n, 0, 0, 0, 1], dtype='<u4').tofile(out / 'shape.u32')
    rgb.tofile(out / 'input.f16')
    ref.tofile(out / 'pool.ref.f16')
    (out / 'receipt.json').write_text(json.dumps({
        'width': w, 'height': h, 'output_codes': n, 'all_finite_codes': finite.size,
        'random_mixed_codes': n - finite.size, 'nonfinite_input': 0,
        'sha256': {p.name: sha(p) for p in out.iterdir()},
    }, indent=2) + '\n')
    print('CPU exact binary16 identities', finite.size, 'mixed', n - finite.size)


if __name__ == '__main__':
    main()
