#!/usr/bin/env python3
"""Fabrique les entrées FP16 et l'oracle FP64 de la tuile RIFE."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--variant', choices=('stride1', 'stride2-ahead', 'stride2-blocked8'), default='stride1')
args = parser.parse_args()
out = Path(__file__).resolve().parent / 'gpu-fixture'
stride = 1 if args.variant == 'stride1' else 2
if stride == 2:
    out /= args.variant
shader = 'stride1.spv' if stride == 1 else 'shader.spv'
ih, iw, cin, ct, taps = 8, 60, 32, 16, 9
x_linear = np.arange(ih * iw * cin)
w_linear = np.arange(ct * taps * cin)
x = ((x_linear * 9 + x_linear // cin * 7) % 31 - 15).reshape(ih, iw, cin) / 32
w = ((w_linear * 13 + w_linear // cin * 11) % 37 - 18).reshape(ct, taps, cin) / 64
w16 = w.astype('<f2').view('<u2').astype(np.uint32)
packed = np.empty((taps * 2, 32, 4), dtype='<u4')
for tap in range(taps):
    for chunk in range(2):
        for lane in range(32):
            for pair in range(4):
                o = lane // 4 + 8 * (pair // 2)
                k = chunk * 16 + 2 * (lane % 4) + 8 * (pair % 2)
                packed[tap * 2 + chunk, lane, pair] = w16[o, tap, k] | (w16[o, tap, k + 1] << np.uint32(16))

out_values = np.zeros((4, 32, ct), dtype=np.float64)
for y in range(4):
    for col in range(32):
        for tap in range(taps):
            iy, ix = y * stride + tap // 3 - 1, col * stride + tap % 3 - 1
            if 0 <= iy < ih and 0 <= ix < iw:
                out_values[y, col] += w[:, tap, :] @ x[iy, ix]

input_values = x
if args.variant == 'stride2-blocked8':
    input_values = x.reshape(ih, iw, cin // 8, 8).transpose(2, 0, 1, 3)
tile_elems = ((4 - 1) * stride + 3) * ((32 - 1) * stride + 3) * (16 + 8)
push = (0, tile_elems, 2 * tile_elems, 768)
data = {
    'input.f16': input_values.astype('<f2').tobytes(),
    'weights.u32': packed.tobytes(),
    'output.ref.f32': out_values.astype('<f4').tobytes(),
    'push.u64': struct.pack('<4Q', *push),
}
for name, payload in data.items():
    (out / name).write_bytes(payload)
metadata = {
    'case': f'native-rife-{args.variant}-fp32-accumulator',
    'workgroup': [128, 1, 1], 'dispatch': [1, 1, 1],
    'output_shape': [4, 32, ct], 'output_values': 4 * 32 * ct,
    'shared_bytes': 32768, 'push_offsets_and_lengths': push,
    'shader_sha256': hashlib.sha256((out / shader).read_bytes()).hexdigest(),
    'files': {name: {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
              for name, payload in data.items()},
}
(out / 'fixture.json').write_text(json.dumps(metadata, indent=2) + '\n')
