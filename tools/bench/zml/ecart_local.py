#!/usr/bin/env python3
"""Mesure en flux les écarts locaux entre exports FFV1 YUV 4:2:0 à 10 bits aux mêmes dates."""
import argparse
from contextlib import ExitStack, contextmanager
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from lecture import frames
from serie import essai_exclusif


@contextmanager
def decoder(binary, video):
    command = [binary, '-v', 'error', '-threads', '2', '-i', str(video), '-map', '0:v:0', '-an',
               '-fps_mode', 'passthrough', '-c:v', 'rawvideo', '-pix_fmt', 'yuv420p10le',
               '-threads', '1', '-f', 'rawvideo', 'pipe:1']
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    try:
        yield process.stdout
        if process.stdout.read(1):
            raise ValueError(f'{video} : trame supplémentaire')
        if process.wait():
            raise ValueError(f'{video} : décodage FFV1 incomplet')
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.kill()
        process.wait()


def read_planes(stream, h, w):
    ch, cw = (h + 1) // 2, (w + 1) // 2
    count = h*w + 2*ch*cw
    raw = stream.read(2*count)
    if len(raw) != 2*count:
        raise ValueError('trame YUV 10 bits tronquée')
    y, u, v = np.split(np.frombuffer(raw, '<u2'), [h*w, h*w + ch*cw])
    return y.reshape(h, w), u.reshape(ch, cw), v.reshape(ch, cw)


def block_sums(array, size):
    """Toutes les fenêtres entières, sans compléter les bords. Sommes exactes des codes source."""
    h, w = array.shape
    # Le préfixe horizontal porte sur w termes, le vertical sur h sommes de size termes.
    upper = int(array.max()) * max(w, h*size)
    dtype = np.int32 if upper <= np.iinfo(np.int32).max else np.int64
    row = np.empty((h, w+1), dtype)
    row[:, 0] = 0
    np.cumsum(array, axis=1, dtype=dtype, out=row[:, 1:])
    cols = np.empty((h+1, w-size+1), dtype)
    cols[0] = 0
    np.cumsum(row[:, size:] - row[:, :-size], axis=0, dtype=dtype, out=cols[1:])
    return cols[size:] - cols[:-size]


def worst_blocks(state, error, index, pts, size):
    absolute = block_sums(error, size)
    squared = block_sums(np.square(error, dtype=np.int32), size)
    for metric, sums in [('mae', absolute), ('rms', squared)]:
        for label, stride in [('glissant', 1), ('aligne', size)]:
            sampled = sums[::stride, ::stride]
            y, x = np.unravel_index(sampled.argmax(), sampled.shape)
            y, x = int(y*stride), int(x*stride)
            maximum = int(sums[y, x])
            key = f'{metric}_{label}'
            if key not in state or maximum > state[key]['somme_10bit']:
                state[key] = {'x': x, 'y': y, 'image': index, 'pts': pts, 'somme_10bit': maximum,
                              'mae_8bit': float(absolute[y, x]) / (size*size*4),
                              'rms_8bit': math.sqrt(float(squared[y, x]) / (size*size)) / 4,
                              'max_abs_10bit': int(error[y:y+size, x:x+size].max())}


def add_sample(state, sample, reference, index, pts, size):
    for plane, current, expected in zip('YUV', sample, reference, strict=True):
        error = np.abs(np.subtract(current, expected, dtype=np.int16))
        y, x = np.unravel_index(error.argmax(), error.shape)
        maximum = int(error[y, x])
        if plane not in state['plans'] or maximum > state['plans'][plane]['max_abs_10bit']:
            state['plans'][plane] = {'max_abs_10bit': maximum, 'x_plan': int(x), 'y_plan': int(y),
                                     'image': index, 'pts': pts, 'candidat': int(current[y, x]),
                                     'reference': int(expected[y, x])}
        if plane == 'Y':
            worst_blocks(state['blocs_Y'], error, index, pts, size)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def measure(args):
    fmt, dates = frames(args, args.candidat)
    h, w = fmt['height'], fmt['width']
    if fmt['pix_fmt'] != 'yuv420p10le' or not 1 <= args.bloc <= min(h, w):
        raise ValueError('YUV420P10LE et taille de bloc couverte par la vidéo requis')
    result = {'candidat': {'path': str(args.candidat), 'sha256': digest(args.candidat)}, 'images': len(dates),
              'taille_luma': [w, h], 'time_base': fmt['time_base'], 'taille_bloc': args.bloc,
              'diviseur_erreur_8bit': 4, 'references': {}}
    with ExitStack() as stack:
        source = stack.enter_context(decoder(args.ffmpeg, args.candidat))
        refs = []
        for label, path in args.reference:
            ref_fmt, ref_dates = frames(args, path)
            keys = ('width', 'height', 'pix_fmt', 'time_base')
            if label in result['references'] or ref_dates != dates or any(fmt[k] != ref_fmt[k] for k in keys):
                raise ValueError(f'{label} : référence dupliquée ou PTS, dimensions ou format différents')
            state = {'path': str(path), 'sha256': digest(path), 'plans': {}, 'blocs_Y': {}}
            result['references'][label] = state
            refs.append((stack.enter_context(decoder(args.ffmpeg, path)), state))
        for index, pts in enumerate(dates):
            sample = read_planes(source, h, w)
            for stream, state in refs:
                add_sample(state, sample, read_planes(stream, h, w), index, int(pts), args.bloc)

    time_base = Fraction(fmt['time_base'])
    for state in result['references'].values():
        for record in [*state['plans'].values(), *state['blocs_Y'].values()]:
            record['secondes'] = float(record['pts'] * time_base)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidat', type=Path, required=True)
    parser.add_argument('--reference', action='append', nargs=2, metavar=('NOM', 'FFV1'), required=True)
    parser.add_argument('--sortie', type=Path, required=True)
    parser.add_argument('--bloc', type=int, default=16)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--ffprobe', default='ffprobe')
    parser.add_argument('--timeout', type=int, default=90, help='limite de lecture des métadonnées en secondes')
    args = parser.parse_args()
    args.reference = [(name, Path(path)) for name, path in args.reference]
    with essai_exclusif():
        result = measure(args)
        with args.sortie.open('x') as out:
            json.dump(result, out, ensure_ascii=False, indent=2)
            out.write('\n')


if __name__ == '__main__':
    main()
