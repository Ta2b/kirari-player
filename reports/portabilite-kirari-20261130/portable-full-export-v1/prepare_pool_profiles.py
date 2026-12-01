#!/usr/bin/env python3
"""Prepare private warm profiles for the three TemporalFix pool experiments."""

import json
from pathlib import Path
import subprocess

import prepare as p
import restore_assets as assets


NAMES = ('slang', 'sycl', 'mlir')
BUILD = p.UP / 'portable-pool-variants-v1' / 'build-receipt.json'
RECEIPT = p.HERE / 'pool-profiles-v1.json'


def derived_models(directory, expected):
    return all(p.sha(directory / name) == digest for name, digest in expected.items())


def payload_fingerprints(inventory):
    return {name: (record['sha256'], record['bytes']) for name, record in inventory.items()}


def prepare_profiles():
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    base = assets.read(p.REC)['variants']['dual_conf']
    parent_cache = Path(base['cache'])
    parent_models = Path(base['models'])
    parent_settings = Path(base['settings'])
    if p.inventory(parent_cache) != base['cache_initial'] or not derived_models(parent_models, base['derived_sha256']):
        raise RuntimeError('Le profil dual de référence a changé')
    compiled = assets.read(BUILD)['variants']
    restored = assets.read(assets.RECEIPT)
    records = {}
    for name in NAMES:
        variant = compiled[name]
        module = Path(variant['module'])
        app = Path(variant['app']['app'])
        if not (variant['compiled'] and variant['entry'] == 'main' and variant['other_shader_blobs_exact']
                and p.sha(app) == variant['app']['sha256'] and p.sha(module) == variant['module_sha256']
                and app.parent == module.parent and app.parent.joinpath('lib').resolve() == Path(restored['assets']) / 'lib'):
            raise RuntimeError('Stage de compilation différent ' + name)
        folder = p.DEST / name
        settings = folder / 'settings'
        runtime = folder / 'profil' / '.cache' / 'kirari'
        folder.mkdir()
        runtime.parent.mkdir(parents=True)
        subprocess.run(['cp', '-a', '--reflink=always', str(parent_models.parent), str(runtime)],
                       check=True, timeout=30)
        cache = runtime / 'engines' / 'vulkan'
        models = runtime / 'modeles'
        if payload_fingerprints(p.inventory(cache)) != payload_fingerprints(base['cache_initial']):
            raise RuntimeError('Les plans du profil divergent ' + name)
        if not derived_models(models, base['derived_sha256']):
            raise RuntimeError('Les modèles du profil divergent ' + name)
        settings.mkdir()
        play = (parent_settings / 'play.toml').read_text()
        play = p.r(play, str(parent_settings / 'moteurs'), str(settings / 'moteurs'))
        (settings / 'play.toml').write_text(play)
        (settings / 'settings.toml').write_bytes((parent_settings / 'settings.toml').read_bytes())
        records[name] = {
            'profile': str(folder), 'settings': str(settings), 'settings_sha256': p.sha(settings / 'play.toml'),
            'engine_settings_sha256': p.sha(settings / 'settings.toml'), 'cache': str(cache),
            'cache_initial': p.inventory(cache), 'models': str(models), 'derived_sha256': base['derived_sha256'],
            'app': str(app), 'app_sha256': p.sha(app), 'module': str(module), 'module_sha256': p.sha(module),
            'pool_shader_sha256': variant['shader_sha256'],
        }
    RECEIPT.write_text(json.dumps({
        'build_sha256': p.sha(BUILD), 'parent_sha256': p.sha(p.REC),
        'assets_sha256': p.sha(assets.RECEIPT), 'variants': records,
        'scope': 'Warm COW clones of the same network plans with three separately compiled pool shaders',
    }, indent=2) + '\n')
    print('CPU pool export profiles PASS', len(records))


if __name__ == '__main__':
    prepare_profiles()
