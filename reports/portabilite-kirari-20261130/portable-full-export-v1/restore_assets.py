#!/usr/bin/env python3
"""Restore the private export stage after the RC11 tmpfs extraction expired."""

import argparse
import json
import os
from pathlib import Path
import shutil
import uuid

import prepare as p
import extend_nvidia as nv


RECEIPT = p.HERE / 'restored-assets-v1.json'
ASSETS = p.DEST / 'rc11-assets'
READER_RECEIPT = p.PUB / 'stage-reader-receipt.json'
SMOKE = p.UP / 'rc11-published-linux-smoke-20261130'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def hashes(directory):
    return {str(path.relative_to(directory)): p.sha(path)
            for path in sorted(directory.rglob('*')) if path.is_file()}


def restore(bundle):
    require(not RECEIPT.exists() and not ASSETS.exists(), 'Utiliser un dossier de restauration neuf')
    require(shutil.disk_usage(p.DEST).free >= 2 * 1024**3, 'Espace réservé au lecteur')
    require(p.sha(bundle / 'BUILD_INFO.txt') == p.sha(SMOKE / 'build-info.txt'), 'Version RC11 différente')
    libraries = read(READER_RECEIPT)['ldd']['kirari']
    require(len(libraries) == 15 and hashes(bundle / 'lib') == libraries, 'Bibliothèques RC11 différentes')
    original = read(p.REC)
    model_hashes = hashes(nv.STAGE / 'models')
    require(len(model_hashes) == 16 and {Path(k).name: v for k, v in model_hashes.items()}
            == read(SMOKE / 'asset-inventory.json')['models'], 'Catalogue de modèles publié différent')
    old_assets = Path(original['public_lib']).parent
    links = ('models', 'fonts', 'lib', 'luts', 'engines.lock', 'kirari.png')
    for variant in ('stock', 'dual_conf'):
        stage = Path(original['variants'][variant]['app']).parent
        for name in links:
            link = stage / name
            require(link.is_symlink() and Path(os.readlink(link)).name == name and not link.exists(),
                    'Lien de stage inattendu ' + str(link))
    ASSETS.mkdir()
    for name in ('fonts', 'lib', 'luts'):
        shutil.copytree(bundle / name, ASSETS / name)
        require(hashes(bundle / name) == hashes(ASSETS / name), 'Copie différente ' + name)
    for name in ('engines.lock', 'kirari.png'):
        shutil.copy2(bundle / name, ASSETS / name)
        require(p.sha(bundle / name) == p.sha(ASSETS / name), 'Copie différente ' + name)
    (ASSETS / 'models').symlink_to(nv.STAGE / 'models', target_is_directory=True)
    preferences = {}
    # Export uses the same engine selection as play. Make all three choices explicit.
    for variant in ('stock', 'dual_conf', 'nvidia'):
        record = read(nv.REC) if variant == 'nvidia' else original['variants'][variant]
        settings = Path(record['settings']) / 'settings.toml'
        backend = 'tensorrt' if variant == 'nvidia' else 'vulkan'
        engines = ['vulkan', 'tensorrt'] if variant == 'nvidia' else ['vulkan']
        with settings.open('x') as out:
            out.write('version = 1\nfirst_run_done = true\n[engines]\n')
            for field in ('chosen', 'installed'):
                out.write(f'{field} = {json.dumps(engines)}\n')
            out.write(f'[engines.preferred]\nupscale = "{backend}"\ninterpolate = "{backend}"\n')
        preferences[variant] = {'path': str(settings), 'sha256': p.sha(settings), 'backend': backend}
        if variant != 'nvidia':
            stage = Path(record['app']).parent
            for name in links:
                tmp = stage / ('.' + name + '.' + uuid.uuid4().hex)
                tmp.symlink_to(ASSETS / name, target_is_directory=(ASSETS / name).is_dir())
                os.replace(tmp, stage / name)
    RECEIPT.write_text(json.dumps({
        'prepare_sha256': p.sha(p.REC), 'nvidia_prepare_sha256': p.sha(nv.REC),
        'old_path': str(old_assets), 'assets': str(ASSETS), 'files': hashes(ASSETS),
        'models': model_hashes, 'preferences': preferences,
        'source_version_sha256': p.sha(bundle / 'BUILD_INFO.txt'), 'gpu_accessed': False,
    }, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    restore(parser.parse_args().bundle.resolve())
