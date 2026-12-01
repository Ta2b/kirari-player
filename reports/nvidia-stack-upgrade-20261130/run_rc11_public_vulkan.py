#!/usr/bin/env python3
"""Témoin lecteur Vulkan RC11 public : 1080p SPAN + RIFE, sans TFix/grade."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib

import run_rc11_public_extended as base


def prepare(out, work):
    base.require(not out.exists(), 'sortie existante')
    out.mkdir()
    profile = work / 'profile-portable-witness-v1'
    profile.mkdir()
    for part in ('cache', 'config', 'data', 'state', 'tmp', 'settings'):
        (profile / part).mkdir()
    old = base.UP / 'combined-11.5'
    app = work / 'app/kirari-linux-x64'
    text = (old / 'settings-warm/play.toml').read_text()
    text, n = re.subn(r'^install_dir = .+$', f'install_dir = {json.dumps(str(profile / "settings/moteurs"))}', text,
                      flags=re.MULTILINE)
    base.require(n == 1, 'répertoire installation moteur absent')
    text, n = re.subn(r'^temporal_fix = "light"$', 'temporal_fix = "off"', text, flags=re.MULTILINE)
    base.require(n == 1, 'réglage TFix historique inattendu')
    cfg = tomllib.loads(text)
    base.require(not cfg['grade']['enabled'] and cfg['updates']['mode'] == 'never', 'grade ou updates inattendu')
    (profile / 'settings/play.toml').write_text(text)
    args = json.loads((old / 'warm.command.json').read_text())['argv']
    source = Path(args[2])
    digest = json.loads((old / 'fixture.json').read_text())['sha256']
    base.require(base.sha(source) == digest, 'fixture vidéo différente')
    models = {}
    for flag in ('--model=', '--rife-model='):
        prev = Path(next(v[len(flag):] for v in args if v.startswith(flag)))
        base.require(prev.is_relative_to(base.STAGE), 'modèle hors du stage de référence')
        new = app / prev.relative_to(base.STAGE)
        base.require(base.sha(new) == base.sha(prev), 'modèle RC11 différent')
        models[flag] = str(new)
    commands = {}
    for label, factor in (('cold-x2', 2), ('warm-x2', 2), ('warm-x7', 7)):
        argv = [str(app / 'kirari'), 'play', str(source), '--debug', '--mute', '--no-resume',
                '--present=wayland', '--window=1280x720', '--seconds=6', '--start=220', '--work-height=1080',
                '--sdr', '--motion=rife', '--no-span-native', '--no-scene-map', f'--rife={factor}',
                *[k + v for k, v in models.items()], f'--data-dir={profile / "settings"}',
                f'--stats={out / label}.tsv', f'--bench-out={out / label}.toml']
        commands[label] = argv
    base.dump(out / 'receipt.json', {'profile': str(profile), 'source_sha256': digest, 'models': models,
                                    'commands': commands, 'grade': False, 'temporalfix': 'off'})


def prepare_drba(out, work):
    """SPAN Vulkan déjà chaud ; seul DistilDRBA démarre sans cache."""
    witness = base.UP / 'rc11-published-vulkan-portable-witness-v1'
    old = json.loads((witness / 'receipt.json').read_text())
    base.require((witness / 'warm-x2.result.json').is_file() and not out.exists(), 'témoin ou sortie inattendus')
    prior = Path(old['profile'])
    base.require(prior.is_relative_to(work) and prior.name == 'profile-portable-witness-v1', 'profil d’origine inattendu')
    profile = work / 'profile-portable-drba-witness-v1'
    profile.mkdir()
    shutil.copytree(prior / 'cache', profile / 'cache')
    for part in ('config', 'data', 'state', 'tmp', 'settings'):
        (profile / part).mkdir()
    text = (prior / 'settings/play.toml').read_text()
    text, n = re.subn(r'^install_dir = .+$', f'install_dir = {json.dumps(str(profile / "settings/moteurs"))}', text,
                      flags=re.MULTILINE)
    base.require(n == 1 and not tomllib.loads(text)['grade']['enabled'], 'configuration témoin différente')
    (profile / 'settings/play.toml').write_text(text)
    app = work / 'app/kirari-linux-x64'
    source = Path(old['commands']['warm-x2'][2])
    base.require(base.sha(source) == old['source_sha256'], 'fixture différente')
    span_cache = {str(p.relative_to(profile / 'cache')): base.sha(p)
                  for p in (profile / 'cache').rglob('*Balanced*.ajpvk') if p.is_file()}
    base.require(bool(span_cache) and not list((profile / 'cache').rglob('*.drbafused')), 'cache Vulkan inattendu')
    model = app / 'models/rife/distil_drba_v2_lite.onnx'
    model_sha = base.sha(model)
    base.require(model_sha == base.sha(base.STAGE / model.relative_to(app)), 'poids DistilDRBA différent')
    commands = {}
    for label in ('cold-x2', 'warm-x2'):
        argv = old['commands']['warm-x2'][:]
        for i, token in enumerate(argv):
            if token == '--motion=rife':
                argv[i] = '--motion=drba'
            elif token.startswith('--data-dir='):
                argv[i] = f'--data-dir={profile / "settings"}'
            elif token.startswith('--stats='):
                argv[i] = f'--stats={out / label}.tsv'
            elif token.startswith('--bench-out='):
                argv[i] = f'--bench-out={out / label}.toml'
        commands[label] = argv
    out.mkdir()
    base.dump(out / 'receipt.json', {'profile': str(profile), 'source_sha256': old['source_sha256'],
                                    'models': old['models'], 'commands': commands, 'grade': False,
                                    'temporalfix': 'off', 'motion': 'drba', 'drba_sha256': model_sha,
                                    'span_cache': span_cache})


def prepare_stock_variant(out, work, variant):
    """Cache témoin cloné, une seule variante de poids nouvelle."""
    lite = variant == 'rife-lite'
    name = 'rc11-published-vulkan-portable-witness-v1' if lite else 'rc11-public-vulkan-drba-v1'
    witness = base.UP / name
    old = json.loads((witness / 'receipt.json').read_text())
    base.require((witness / 'warm-x2.result.json').is_file() and not out.exists(), 'témoin différent')
    prior = Path(old['profile'])
    base.require(prior.is_relative_to(work), 'profil d’origine différent')
    profile = work / f'profile-portable-{variant}-witness-v1'
    profile.mkdir()
    shutil.copytree(prior / 'cache', profile / 'cache')
    for part in ('config', 'data', 'state', 'tmp', 'settings'):
        (profile / part).mkdir()
    text = (prior / 'settings/play.toml').read_text()
    text, n = re.subn(r'^install_dir = .+$', f'install_dir = {json.dumps(str(profile / "settings/moteurs"))}', text,
                      flags=re.MULTILINE)
    cfg = tomllib.loads(text)
    base.require(n == 1 and not cfg['grade']['enabled'], 'configuration différente')
    (profile / 'settings/play.toml').write_text(text)
    source = Path(old['commands']['warm-x2'][2])
    base.require(base.sha(source) == old['source_sha256'], 'fixture différente')
    app = work / 'app/kirari-linux-x64'
    models = dict(old['models'])
    flag = '--rife-model=' if lite else '--model='
    model = Path(models[flag]).with_name('rife_v4.22_lite.onnx' if lite else base.C48_MODEL)
    base.require(model.is_relative_to(app) and base.sha(model) == base.sha(base.STAGE / model.relative_to(app)),
                 'nouveaux poids publics différents')
    models[flag] = str(model)
    cache = profile / 'cache'
    base.require(not list(cache.rglob(f'{model.stem}*.ajpvk')), 'nouveaux poids déjà en cache')
    fixed = {str(p.relative_to(cache)): base.sha(p) for p in cache.rglob('*.ajpvk') if p.is_file()}
    base.require(bool(fixed), 'cache témoin vide')
    labels = ('cold-x2', 'warm-x2') if lite else ('cold-x2', 'warm-x7')
    commands = {}
    for label in labels:
        argv = old['commands']['warm-x2'][:]
        for i, token in enumerate(argv):
            if token.startswith(flag):
                argv[i] = flag + str(model)
            elif token.startswith('--rife=') and label == 'warm-x7':
                argv[i] = '--rife=7'
            elif token.startswith('--data-dir='):
                argv[i] = f'--data-dir={profile / "settings"}'
            elif token.startswith('--stats='):
                argv[i] = f'--stats={out / label}.tsv'
            elif token.startswith('--bench-out='):
                argv[i] = f'--bench-out={out / label}.toml'
        commands[label] = argv
    receipt = {'profile': str(profile), 'source_sha256': old['source_sha256'], 'models': models,
               'commands': commands, 'grade': False, 'temporalfix': 'off', 'variant': variant,
               'variant_model_sha256': base.sha(model), 'fixed_cache': fixed}
    if not lite:
        receipt.update({k: old[k] for k in ('motion', 'drba_sha256', 'span_cache')})
    out.mkdir()
    base.dump(out / 'receipt.json', receipt)


def run(out, work, labels):
    receipt = json.loads((out / 'receipt.json').read_text())
    profile = Path(receipt['profile'])
    base.require(profile.is_relative_to(work), 'profil hors du scratch')
    app = work / 'app/kirari-linux-x64'
    env = {**os.environ, 'HOME': str(profile), 'TMPDIR': str(profile / 'tmp'), 'TMP': str(profile / 'tmp'),
           'TEMP': str(profile / 'tmp'), 'XDG_DATA_HOME': str(profile / 'data'),
           'XDG_CONFIG_HOME': str(profile / 'config'), 'XDG_CACHE_HOME': str(profile / 'cache'),
           'XDG_STATE_HOME': str(profile / 'state'), 'LD_LIBRARY_PATH': str(app / 'lib'),
           'SDL_VIDEODRIVER': 'wayland'}
    env.pop('LD_PRELOAD', None)
    sys.path.insert(0, str(base.ROOT / 'tools/bench'))
    from nvidia_ablation_e2e import presentation_evidence
    commands = dict(receipt['commands'])
    if receipt.get('motion') == 'drba' and 'warm-x7' in labels and 'warm-x7' not in commands:
        base.require((out / 'warm-x2.result.json').is_file(), 'DistilDRBA chaud ×2 non qualifié')
        argv = [('--rife=7' if token == '--rife=2' else
                 f'--stats={out / "warm-x7"}.tsv' if token.startswith('--stats=') else
                 f'--bench-out={out / "warm-x7"}.toml' if token.startswith('--bench-out=') else token)
                for token in commands['warm-x2']]
        base.require('--rife=7' in argv, 'facteur différent')
        base.dump(out / 'warm-x7.command.json', {'argv': argv, 'profile': str(profile), 'source_sha256': receipt['source_sha256']})
        commands['warm-x7'] = argv
    base.require(set(labels) <= set(commands), 'phase inconnue pour ce profil')
    for label, argv in commands.items():
        if label not in labels:
            continue
        if label != 'cold-x2':
            base.require((out / 'cold-x2.result.json').is_file(), 'témoin froid non qualifié')
        base.require(argv[0] == str(app / 'kirari'), 'lecteur différent')
        for name in ('kirari', 'trtexec', 'nvcc'):
            base.require(subprocess.run(['pgrep', '-x', name], stdout=subprocess.DEVNULL).returncode == 1,
                         f'concurrent GPU : {name}')
        with (out / f'{label}.gpu.tsv').open('x') as telemetry, (out / f'{label}.log').open('x') as log:
            sampler = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,clocks.sm,temperature.gpu,memory.used,power.draw',
                                        '--format=csv,noheader,nounits', '-lms', '250'], stdout=telemetry, stderr=subprocess.STDOUT)
            try:
                try:
                    rc = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        timeout=240 if label == 'cold-x2' else 90).returncode
                except subprocess.TimeoutExpired:
                    rc = 124
            finally:
                sampler.terminate()
                sampler.wait(timeout=10)
        (out / f'{label}.exit').write_text(f'{rc}\n')
        base.require(rc == 0, f'{label} : lecteur exit {rc}')
        log = (out / f'{label}.log').read_text()
        data = tomllib.loads((out / f'{label}.toml').read_text())
        rife_name = Path(receipt['models']['--rife-model=']).name
        base.require(data['engine'] == 'vulkan' and data['gpu'] == base.GPU and data['new_frames'] > 0 and
                     data['rife_model'] == rife_name and data['work_height'] == 1080,
                     'route Vulkan/RIFE non confirmée')
        base.require(data['span_variant'] and 'TensorRT 11.5 : bibliothèque chargée' not in log,
                     'SPAN absent ou bibliothèque NVIDIA chargée')
        if receipt.get('motion') == 'drba':
            model = app / 'models/rife/distil_drba_v2_lite.onnx'
            base.require(base.sha(model) == receipt['drba_sha256'] and 'DistilDRBA fusionné chargé' in log and
                         not re.search(r'RIFE à la place|lecture sans elle|DeviceLost', log, re.I),
                         'route DistilDRBA Vulkan fusionnée non confirmée')
            base.require(all(base.sha(profile / 'cache' / name) == digest for name, digest in receipt['span_cache'].items()),
                         'cache SPAN témoin altéré')
        if receipt.get('variant'):
            lite = receipt['variant'] == 'rife-lite'
            model = Path(receipt['models']['--rife-model=' if lite else '--model='])
            role = 'RIFE' if lite else 'SPAN'
            base.require(base.sha(model) == receipt['variant_model_sha256'] and
                         re.search(rf'moteur {role} {re.escape(model.stem)}-[0-9a-f]+\.ajpvk', log),
                         'nouveau modèle Vulkan non confirmé')
            base.require(all(base.sha(profile / 'cache' / name) == digest for name, digest in receipt['fixed_cache'].items()),
                         'plans témoin altérés')
        ev = presentation_evidence(str(out / label))
        base.require(not ev['validation'], 'présentation invalide')
        base.dump(out / f'{label}.result.json', {'metrics': data, 'presentation': ev,
                                                'scope': 'Vulkan public, bureau actif, diagnostic'})
        print(label, data['new_frames'], 'fraîches', ev['feedback'], 'confirmées', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--prepare-drba', action='store_true')
    mode.add_argument('--prepare-stock', choices=('rife-lite', 'drba-c48'))
    mode.add_argument('--local-authorized', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--case', action='append', choices=('cold-x2', 'warm-x2', 'warm-x7'))
    a = p.parse_args()
    out = a.out.resolve()
    base.require(out.parent == base.UP, 'sortie hors chantier')
    work = base.scratch()
    if a.prepare_only:
        prepare(out, work)
    elif a.prepare_drba:
        prepare_drba(out, work)
    elif a.prepare_stock:
        prepare_stock_variant(out, work, a.prepare_stock)
    else:
        with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a1, (base.ROOT / 'build/chantier-nvidia/rtx.lock').open('rb') as a2:
            for lock in (a1, a2):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(out, work, a.case or ('cold-x2', 'warm-x2', 'warm-x7'))


if __name__ == '__main__':
    main()
