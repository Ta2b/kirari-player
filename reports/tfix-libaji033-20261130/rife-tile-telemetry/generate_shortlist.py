#!/usr/bin/env python3
"""Génère les trois premières tuiles d'un relevé, puis vérifie sur un relevé distinct."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from read_trace import CONFIG_FIELDS, SHAPE_FIELDS, decode


HERE = Path(__file__).resolve().parent


def load_run(folder):
    log = (folder / 'open.log').read_bytes()
    summary = json.loads((folder / 'summary.json').read_text())
    sha = hashlib.sha256(log).hexdigest()
    if sha != summary['log_sha256'] or not summary['native_retained']:
        raise ValueError(f'Trace ou verdict différent {folder}')
    run, = decode(log)['runs']
    if (run['model_width'], run['model_height'], run['tensorrt_headers_build']) != (1920, 1088, 63):
        raise ValueError('Forme ou version RIFE hors du profil')
    if run['status'] != 'trial_ok' or len(run['piece_sha256']) != 6 or not run['layers']:
        raise ValueError('Trace RIFE incomplète')
    return run, sha


def fields(values, names):
    return tuple(values[name] for name in names)


def base(config):
    # La variante résidente est évaluée après le choix de la tuile principale.
    return (*fields(config, CONFIG_FIELDS)[:-1], 0)


def select(layer):
    candidates = layer['candidates']
    eligible = [c for c in candidates if c['status'] == 'eligible']
    if not eligible or any(not math.isfinite(c['score_ms']) or c['score_ms'] <= 0 for c in eligible):
        raise ValueError('Scores de présélection invalides')
    ranked = sorted(eligible, key=lambda c: c['score_ms'])
    configs = tuple(dict.fromkeys(base(c['config']) for c in ranked))
    return configs[:3]


def cpp_row(shape, configs):
    def array(size, values):
        return f'std::array<int, {size}>{{' + ', '.join(map(str, values)) + '}'

    variants = ', '.join(array(8, config) for config in configs)
    return '  Entry{' + array(17, shape) + f', std::array<std::array<int, 8>, 3>{{{variants}}}, {len(configs)}}},'


def generate():
    a, sha_a = load_run(HERE / 'trace-rc11-desktop-v2')
    b, sha_b = load_run(HERE / 'trace-rc11-desktop-v3')
    baseline = json.loads((HERE / 'rc11-probe-v3/receipt.json').read_text())
    identity = a['verdict_identity']
    if identity.split('|')[-2] != baseline['fingerprints']['RIFE']:
        raise ValueError('La trace de calibration ne correspond pas au module de référence')
    for key in ('piece_sha256', 'verdict_identity', 'cuda_runtime', 'tensorrt_runtime', 'sm_count'):
        if a[key] != b[key]:
            raise ValueError(f'Identités de calibration et de contrôle différentes {key}')
    rows = {}
    choices = 0
    for layer, validation in zip(a['layers'], b['layers'], strict=True):
        shape = fields(layer['shape'], SHAPE_FIELDS)
        if shape != fields(validation['shape'], SHAPE_FIELDS) or shape in rows:
            raise ValueError('Forme de couche différente ou dupliquée')
        configs = select(layer)
        for sample in (layer, validation):
            winner = sample['candidates'][sample['winner']]
            if winner['status'] != 'eligible' or base(winner['config']) not in configs:
                raise ValueError(f'Le gagnant du contrôle manque à la présélection {shape}')
        rows[shape] = configs
        choices += len(configs)
    header = '\n'.join([
        '#pragma once', '', '#include <array>', '#include <string_view>', '',
        'namespace kirari::gpu::cuda::rife_tile_shortlist {',
        'struct Entry {', '  std::array<int, 17> shape;', '  std::array<std::array<int, 8>, 3> configs;',
        '  int count;', '};', '',
        'inline constexpr char kIdentity[] = ' + json.dumps(identity) + ';',
        'inline constexpr std::array<std::string_view, 6> kPieceSha256{',
        *(f'    "{digest}",' for digest in a['piece_sha256']), '};',
        f'inline constexpr std::array<Entry, {len(rows)}> kRows{{',
        *(cpp_row(shape, cfgs) for shape, cfgs in sorted(rows.items())),
        '};', '}  // namespace kirari::gpu::cuda::rife_tile_shortlist', '',
    ])
    receipt = {'calibration_log_sha256': sha_a, 'heldout_log_sha256': sha_b,
               'calibration_fingerprint': baseline['fingerprints']['RIFE'], 'layers': len(rows),
               'base_configs': choices, 'heldout_winners_covered': len(rows),
               'header_sha256': hashlib.sha256(header.encode()).hexdigest()}
    return header, receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    data, proof = generate()
    args.out.mkdir()
    (args.out / 'rife_tile_shortlist_data.h').write_text(data)
    (args.out / 'generation.json').write_text(json.dumps(proof, indent=2) + '\n')
