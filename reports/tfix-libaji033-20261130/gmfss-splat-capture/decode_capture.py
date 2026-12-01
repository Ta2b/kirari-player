"""Décode le paquet de diagnostic GMFSS en NPZ, sans réordonner les contributions."""

import argparse
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'gmfss-ordered-splat'))
from order_oracle import audit, reductions

HEADER = struct.Struct('<8s8I')
ROW = struct.Struct('<II')
TERM = struct.Struct('<If')
PACKET_LIMIT = HEADER.size + 16 * (ROW.size + 193 * 2 + 128 * (TERM.size + 192 * 2))


@dataclass
class Capture:
    arrays: dict
    global_dst: np.ndarray
    counts: np.ndarray
    gpu: np.ndarray
    width: int
    height: int
    origin: tuple
    roi: tuple
    coverage: int

    @property
    def pixels(self):
        return self.global_dst.size


def decode(data):
    if len(data) < HEADER.size or len(data) > PACKET_LIMIT:
        raise ValueError('taille du paquet hors limites')
    magic, width, height, channels, x, y, rw, rh, coverage = HEADER.unpack_from(data)
    if magic != b'KGSPLT1\0':
        raise ValueError('signature du paquet invalide')
    if not (0 < width * height <= 960 * 576 and 0 < channels <= 192 and rw * rh in range(1, 17)
            and x + rw <= width and y + rh <= height and coverage in (0, 1)):
        raise ValueError('forme, ROI ou couverture hors contrat')
    global_dst = np.array([(y + dy) * width + x + dx for dy in range(rh) for dx in range(rw)],
                          dtype=np.int64)
    out_channels = channels + coverage
    gpu = np.empty((rw * rh, out_channels), dtype=np.float16)
    counts = np.empty(rw * rh, dtype=np.uint32)
    rows, pos = [], HEADER.size
    term_type = np.dtype([('key', '<u4'), ('weights', '<f4'), ('values', '<f2', (channels,))])

    def read(size):
        nonlocal pos
        if pos + size > len(data):
            raise ValueError('paquet tronqué')
        view = memoryview(data)[pos:pos + size]
        pos += size
        return view

    for dst, global_id in enumerate(global_dst):
        count, status = ROW.unpack(read(ROW.size))
        if status:
            raise ValueError(f'statut de capture {status} pour la destination globale {global_id}')
        if count > 128:
            raise ValueError(f'route dense non rejouable : destination globale {global_id}, {count} termes')
        counts[dst] = count
        gpu[dst] = np.frombuffer(read(out_channels * 2), dtype='<f2')
        rows.append(np.frombuffer(read(count * term_type.itemsize), dtype=term_type))
    if pos != len(data):
        raise ValueError('octets en surplus')

    terms = np.concatenate(rows)
    keys = terms['key'].astype(np.uint64)
    if np.any(keys >= 4 * width * height) or np.unique(keys).size != keys.size:
        raise ValueError('identifiant de coin hors grille ou non unique')
    arrays = dict(dst=np.repeat(np.arange(rw * rh, dtype=np.int64), counts), key=keys,
                  weights=terms['weights'].astype(np.float32), values=terms['values'].astype(np.float16))
    return Capture(arrays, global_dst, counts, gpu, width, height, (x, y), (rw, rh), coverage)


def save_npz(cap, path):
    dst, key, weights, values = (cap.arrays[k] for k in ('dst', 'key', 'weights', 'values'))
    stock, _, _ = reductions(dst, key, weights, values, cap.pixels)
    if not cap.coverage:
        stock = stock[:, :-1]
    mismatches = np.count_nonzero(stock.view(np.uint16) != cap.gpu.view(np.uint16))
    if mismatches:
        raise ValueError(f'rejeu stock FP32→FP16 différent du GPU : {mismatches} mots')
    result = audit(dst, key, weights, values, cap.pixels)
    result.update(gpu_stock_words_mismatch=int(mismatches), pixels=cap.pixels, global_dst=cap.global_dst.tolist())
    with Path(path).open('xb') as fp:
        np.savez(fp, **cap.arrays, global_dst=cap.global_dst, counts=cap.counts, gpu_stock=cap.gpu,
                 padded_wh=np.array([cap.width, cap.height], dtype=np.int32),
                 roi_xywh=np.array((*cap.origin, *cap.roi), dtype=np.int32))
    return result


if __name__ == '__main__':
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument('packet', type=Path)
    command.add_argument('npz', type=Path)
    args = command.parse_args()
    try:
        with args.packet.open('rb') as fp:
            capture = decode(fp.read(PACKET_LIMIT + 1))
        print(json.dumps(save_npz(capture, args.npz), ensure_ascii=False))
    except (OSError, ValueError) as exc:
        command.exit(2, f'capture refusée : {exc}\n')
