"""Prépare/contrôle les fichiers du futur probe CUDA, sans utiliser le GPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from conf_filter_cpu import tiled_downsample
from test_conf_filter_cpu import cases, direct_current, reference, report_metrics


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def prepare(args):
    selected = next((source for name, source in cases() if name == args.case), None)
    if selected is None or not 1 <= args.supports <= 6:
        raise ValueError('cas inconnu ou nombre d’appuis hors domaine')
    args.directory.mkdir(mode=0o700)
    source = np.stack([np.roll(selected, (k, 3*k), axis=(1, 2)) for k in range(args.supports)])
    _, _, h, w = source.shape
    path = args.directory / 'input.f16'
    source.tofile(path)
    proof = {'case': args.case, 'shape': [args.supports, 6, h, w], 'input_sha256': digest(path)}
    (args.directory / 'fixture.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(f'{args.supports} {h} {w} {path}')


def verify(args):
    proof = json.loads((args.directory / 'fixture.json').read_text())
    shape = tuple(proof['shape'])
    source_path = args.directory / 'input.f16'
    if digest(source_path) != proof['input_sha256']:
        raise ValueError('entrée modifiée')
    source = np.fromfile(source_path, np.float16).reshape(shape)
    expected_shape = (shape[0], 6, shape[2]//2, shape[3]//2)
    output = np.fromfile(args.directory / 'output.f32', np.float32).reshape(expected_shape)
    reports = []
    for i in range(shape[0]):
        cpu = tiled_downsample(source[i])
        # Les FMA explicites de la variante doivent produire les mêmes mots FP32 sur ces entrées finies.
        np.testing.assert_array_equal(cpu.view(np.uint32), output[i].view(np.uint32))
        reports.append(report_metrics(source[i], output[i], direct_current(source[i]),
                                      reference(source[i], np.float32), reference(source[i], np.float64)))
    info = {'output_sha256': digest(args.directory / 'output.f32'), 'matches_cpu_fma_words': True, 'reports': reports}
    (args.directory / 'verification.json').write_text(json.dumps(info, indent=2) + '\n')
    print(f'{shape[0]} appuis : mêmes mots FP32 que le prototype CPU et borne indépendante valide')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('directory', type=Path)
    prep.add_argument('--case', default='random-34x62')
    prep.add_argument('--supports', type=int, default=6)
    check = sub.add_parser('verify')
    check.add_argument('directory', type=Path)
    args = p.parse_args()
    (prepare if args.action == 'prepare' else verify)(args)


if __name__ == '__main__':
    main()
