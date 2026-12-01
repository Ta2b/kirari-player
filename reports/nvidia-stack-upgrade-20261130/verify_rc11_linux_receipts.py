#!/usr/bin/env python3
"""Relit les preuves du paquet Linux RC11, sans charger de GPU ni de constructeur."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tomllib


COMMIT = 'fb6b1b58d4d3054904bbaff3ec60e23b322b2168'
GPU = 'NVIDIA GeForce RTX 4070 Ti'
ASSETS = {
    'kirari-linux-x64.tar.gz': '8db4095b3fc0f20f390c80ab7b99eddae6f68a6e330faea80d9f44e123bb6217',
    'engines.lock': '94e1237ffe022546dbe3111d4786b4c483463f3b327efbfc19dbfdd3ee6147f6',
    'kirari-engine-tensorrt-linux-x64.tar.gz': '6b3cba0bb25c71e4994fca092185a93b9c6f9bdb7f61187a1392de666ea80276',
}


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def lock(path):
    rows = {}
    for line in path.read_text().splitlines():
        digest, name = line.split(None, 1)
        require(re.fullmatch(r'[0-9a-f]{64}', digest) and name not in rows, f'reçu mal formé : {path}')
        rows[name] = digest
    require(bool(rows), f'reçu vide : {path}')
    return rows


def phases(directory):
    def result(label, engine, model=None):
        require((directory / f'{label}.exit').read_text().strip() == '0', f'{label} : exit non nul')
        data = tomllib.loads((directory / f'{label}.toml').read_text())
        log = (directory / f'{label}.log').read_text()
        require(data['engine'] == engine and data['gpu'] == GPU and data['new_frames'] > 0,
                f'{label} : backend, GPU ou présentation différents')
        if engine == 'tensorrt':
            require('TensorRT 110500 sur ' + GPU in log and 'construction de' not in log and
                    'RIFE à la place' not in log and 'DeviceLost' not in log, f'{label} : route invalide')
            require(model is None or data['rife_model'] == model, f'{label} : modèle inattendu')
        return {'fresh': data['new_frames'], 'dropped': data['dropped'], 'missing': data['missing']}, log

    def unchanged(label, before_label=None, allowed=None):
        a = lock(directory / f'{before_label or label + "-before"}.sha256')
        b = lock(directory / f'{label}-after.sha256')
        if allowed is None:
            require(a == b, f'{label} : cache modifié')
        else:
            require(all(b.get(k) == v for k, v in a.items()) and
                    all(allowed(k) for k in set(b) - set(a)), f'{label} : cache modifié')
        return len([key for key in a if key.endswith('.engine')])

    log = (directory / 'cache-only.log').read_text()
    require((directory / 'cache-only.exit').read_text().strip() == '1' and
            'plans en cache uniquement, constructeur désactivé' in log and
            'plan TensorRT absent ou invalide ; construction locale désactivée' in log and
            'construction de' not in log, 'cache vide : refus non confirmé')
    results = {'cache-only-empty': 'expected-refusal'}
    results['vulkan-direct'], _ = result('vulkan-direct', 'vulkan')
    for label, model, before in [('warm-archive', None, None), ('rife-lite-warm', 'rife_v4.22_lite.onnx', None),
                                 ('rife425-warm', 'rife_v4.25.onnx', 'rife425-warm-before-with-verdict'),
                                 ('drba-warm', 'rife_v4.22_lite.onnx', None)]:
        entry, log = result(label, 'tensorrt', model)
        allowed = (lambda key: bool(re.fullmatch(r'rife-natif-[0-9a-f]{16}\.verdict', Path(key).name))) \
            if label == 'rife-lite-warm' else None
        entry['plans'] = unchanged(label, before, allowed)
        require('stabilisation temporelle light fusionnée' in log and 'moteur en cache' in log,
                f'{label} : SPAN/TemporalFix non confirmés')
        if label.startswith('rife'):
            require('RIFE fusionné chargé' in log, f'{label} : RIFE non confirmé')
        if label == 'drba-warm':
            require('DistilDRBA fusionné' in log, f'{label} : DRBA non confirmé')
        results[label] = entry
    entry, log = result('gmfss-warm', 'tensorrt')
    require('GMFSS union refusé' not in log and 'moteur GMFSS (fusion)' in log, 'GMFSS non confirmé')
    before = lock(directory / 'gmfss-warm-before.sha256')
    after = lock(directory / 'gmfss-warm-after.sha256')
    plans = lambda rows: {k: v for k, v in rows.items() if k.endswith(('.engine', '.engine.sha256', '.cache'))}
    require(plans(before) == plans(after) and len([k for k in before if k.endswith('.engine')]) == 4,
            'GMFSS : quatre plans ou reçus modifiés')
    present = json.loads((directory / 'gmfss-warm.presentation.json').read_text())
    require(present['fresh'] == entry['fresh'] and present['coverage'] >= .9 and not present['validation'],
            'GMFSS : retours Wayland invalides')
    results['gmfss-warm'] = {**entry, 'confirmed': present['feedback'], 'plans': 4}
    if (directory / 'vulkan-cold-bounded.exit').is_file():
        results['vulkan-cold-bounded'], log = result('vulkan-cold-bounded', 'vulkan')
        require('moteur SPAN prêt en' in log and 'le moteur vulkan ne la fait pas tourner (TensorRT seulement)' in log,
                'Vulkan : SPAN ou limite TemporalFix non documentée')
        results['vulkan-cold-bounded']['temporalfix'] = 'unsupported-explicitly'
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--live-assets', action='store_true', help='réauthentifie les trois archives et binaires RAM')
    args = p.parse_args()
    folder = args.directory.resolve()
    require((folder / 'build-info.txt').read_text().splitlines() == ['version v0.13.0-rc.11', f'commit {COMMIT}'],
            'commit différent')
    require(set((folder / 'sha256-check.log').read_text().splitlines()) == {f'{key}: OK' for key in ASSETS},
            'preuve archives incomplète')
    inventory = json.loads((folder / 'asset-inventory.json').read_text())
    require(len(inventory['models']) == 16 and len(inventory['vendor']) == 8, 'inventaire incomplet')
    for name in ('module', 'vulkan'):
        require('$0x42,%eax' in (folder / f'{name}.abi.txt').read_text() and
                '$0xb7be1118b57903de,%rax' in (folder / f'{name}.layout.txt').read_text(), 'ABI différente')
    binaries = lock(folder / 'executables.sha256')
    require(len(binaries) == 3, 'binaires incomplets')
    if args.live_assets:
        scratch = Path((folder / 'scratch.txt').read_text().strip())
        require(scratch.parent == Path('/dev/shm') and scratch.name.startswith('kirari-rc11-published.'),
                'scratch inattendu')
        for name, digest in ASSETS.items():
            require(sha(scratch / name) == digest, f'archive modifiée : {name}')
        for name, digest in binaries.items():
            require(Path(name).is_relative_to(scratch) and sha(Path(name)) == digest, f'binaire modifié : {name}')
        app = scratch / 'app/kirari-linux-x64'
        model_files = {p.name: p for p in (app / 'models').rglob('*.onnx')}
        require(model_files.keys() == inventory['models'].keys() and
                all(sha(model_files[name]) == digest for name, digest in inventory['models'].items()),
                'modèle ONNX publié modifié')
        vendor_lock = tomllib.loads((folder.parent / 'rc11-signed-publication-20261130/engines-nvidia.lock').read_text())
        vendors = {e['name']: e for e in vendor_lock['vendor_file']
                   if e['platform'] == 'linux' and e.get('arch', '') in ('', 'sm89')}
        require(inventory['vendor'] == {name: e['sha256'] for name, e in vendors.items()},
                'inventaire NVIDIA différent du verrou signé')
        for name, entry in vendors.items():
            file = scratch / 'module' / name
            require(file.stat().st_size == entry['size'] and sha(file) == entry['sha256'],
                    f'octets NVIDIA modifiés : {name}')
    print(json.dumps({'commit': COMMIT, 'live_assets_revalidated': args.live_assets, 'phases': phases(folder),
                      'scope': 'preuves fonctionnelles Linux Ada, caches chauds, sans installation ni performance'}, indent=2))


if __name__ == '__main__':
    main()
