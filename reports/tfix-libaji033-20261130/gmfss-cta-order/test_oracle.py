"""Contrôle CPU de l'extension sur les entrées authentifiées, sans écrire le flux."""
import hashlib
import struct
import subprocess
import sys
from pathlib import Path

from oracle_crop import SOURCE, verify


def sections(payload, width):
    h, w, a1, a2 = struct.unpack_from('<iiff', payload)
    assert (h, w, a1, a2) == (13, width, 0.4111328125, 0.17822265625)
    start = 16 + 64 * (128 + 64) * 9 * 2 + 2 * 64 * 4
    shapes = [128, 64, 64]
    tensors = []
    for channels in shapes:
        pitch = width * channels * 2
        tensors.append([payload[start + y * pitch:start + (y + 1) * pitch] for y in range(h)])
        start += h * pitch
    assert len(payload) == start
    return payload[8:16 + 64 * (128 + 64) * 9 * 2 + 2 * 64 * 4], tensors


def main(path):
    verify(path)
    old = subprocess.check_output([sys.executable, '-B', str(SOURCE), str(path), '--odd'])
    new = subprocess.check_output([sys.executable, '-B', str(Path(__file__).with_name('oracle_crop.py')),
                                   str(path), '--odd35'])
    prefix_old, tensors_old = sections(old, 19)
    prefix_new, tensors_new = sections(new, 35)
    assert prefix_old == prefix_new, 'les poids ou pentes diffèrent'
    for i, (a, b) in enumerate(zip(tensors_old, tensors_new, strict=True)):
        stride = 256 if i == 0 else 128
        common = (19 - i) * stride  # rayon effectif: entrée 0, Conv 1, cascade 2
        assert all(x[:common] == y[:common] for x, y in zip(a, b, strict=True)), f'intérieur {i}'
        if i:
            assert any(x[common:] != y[common:len(x)] for x, y in zip(a, b, strict=True)), f'bord {i}'
    print(f'CPU indépendant : 13×19={len(old)} o ; 13×35={len(new)} o ; intérieur exact, bords recalculés')
    print(f'13×19 sha256={hashlib.sha256(old).hexdigest()}')
    print(f'13×35 sha256={hashlib.sha256(new).hexdigest()}')


if __name__ == '__main__':
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit('usage : python -B test_oracle.py DOSSIER_ORACLE (sans -O)')
    main(Path(sys.argv[1]))
