#!/usr/bin/env python3
"""Lecture publique RC11 : même coupe/EOF 24 trames sur RIFE Lite et DistilDRBA."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

import run_rc11_public_extended as base


MOTION = base.UP / 'rc11-public-motion1080-v2'
ROUTES = {'rife-lite': ('RIFE', 'RIFE fusionné chargé'),
          'drba': ('DistilDRBA', 'DistilDRBA fusionné chargé')}


def exercise(out, work, label):
    warm = json.loads((MOTION / f'{label}-warm.command.json').read_text())
    result = json.loads((MOTION / f'{label}-warm.result.json').read_text())
    provenance = json.loads((MOTION / 'receipt.json').read_text())
    profile = Path(warm['profile'])
    base.require(profile.is_relative_to(work) and profile.name == f'profile-{MOTION.name}-{label}',
                 'profil privé différent')
    binary = profile / 'bin/kirari'
    public = work / 'app/kirari-linux-x64/kirari'
    module = profile / 'bin/kirari_backend_tensorrt.so'
    base.require(base.sha(binary) == base.sha(public) and base.sha(module) == provenance['module_sha256'],
                 'binaire/module public différent')
    base.require(not tomllib.loads((profile / 'settings/play.toml').read_text())['grade']['enabled'], 'grade actif')
    engines = profile / 'cache/kirari/engines'
    before = base.plan_hashes(engines)
    base.require(before == result['plans'] == warm['plans_before'], 'cache qualifié différent')
    for name, digest in before.items():
        base.require((engines / (name + '.sha256')).read_text().split()[0] == digest, 'preuve cache différente')
    base.require(base.sha(base.CUT_SOURCE) == base.CUT_SOURCE_SHA, 'fixture différente')
    argv = warm['argv'][:]
    base.require(argv[0] == str(binary) and '--rife=2' in argv and '--trt-cache-only' in argv and
                 '--start=220' in argv and '--seconds=6' in argv, 'recette témoin différente')
    argv[2] = str(base.CUT_SOURCE)
    for i, arg in enumerate(argv):
        if arg == '--start=220':
            argv[i] = '--start=0'
        elif arg.startswith('--stats='):
            argv[i] = f'--stats={out / label}.tsv'
        elif arg.startswith('--bench-out='):
            argv[i] = f'--bench-out={out / label}.toml'
    base.dump(out / f'{label}.command.json', {'argv': argv, 'profile': str(profile), 'plans_before': before,
                                             'source_sha256': base.CUT_SOURCE_SHA, 'grade': False})
    env = {**os.environ, 'HOME': str(profile), 'TMPDIR': str(profile / 'tmp'), 'TMP': str(profile / 'tmp'),
           'TEMP': str(profile / 'tmp'), 'XDG_DATA_HOME': str(profile / 'data'),
           'XDG_CONFIG_HOME': str(profile / 'config'), 'XDG_CACHE_HOME': str(profile / 'cache'),
           'XDG_STATE_HOME': str(profile / 'state'), 'LD_LIBRARY_PATH': f'{profile / "bin/lib"}:{profile / "bin"}',
           'SDL_VIDEODRIVER': 'wayland'}
    env.pop('LD_PRELOAD', None)
    with (out / f'{label}.log').open('x') as log:
        try:
            rc = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=90).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    (out / f'{label}.exit').write_text(f'{rc}\n')
    after = base.plan_hashes(engines)
    base.require(rc == 0 and before == after, 'lecteur ou plans ont échoué')
    log = (out / f'{label}.log').read_text()
    motion, loaded = ROUTES[label]
    base.require('TensorRT 110500 sur' in log and 'constructeur désactivé' in log and
                 loaded in log and 'stabilisation temporelle light fusionnée' in log and
                 not re.search(r'DeviceLost|construction de aji-v3-|RIFE à la place|lecture sans elle', log, re.I),
                 'recette incorrecte ou repli')
    info = tomllib.loads((out / f'{label}.toml').read_text())
    base.require(info['engine'] == 'tensorrt' and info['gpu'] == base.GPU and info['work_height'] == 1080 and
                 info['span_variant'] == 'FP16 native', 'backend ou forme incorrects')
    sys.path.insert(0, str(base.ROOT / 'tools/bench'))
    from nvidia_ablation_e2e import presentation_evidence
    ev = presentation_evidence(str(out / label))
    counts = re.search(rf'{motion} ×2 : (\d+) paires, (\d+) interpolées, (\d+) coupes de scène, (\d+) dessins tenus', log)
    tfix = re.search(r'stabilisation temporelle : (\d+) passes, (\d+) reflétées à un bord, (\d+) ingestions', log)
    base.require(not ev['validation'] and ev['first_pts_us'] <= 1000 and 958000 <= ev['last_pts_us'] <= 960000,
                 'PTS ou présentation de fin invalides')
    base.require(counts and int(counts[1]) == 23 and int(counts[3]) >= 1 and
                 tfix and int(tfix[1]) == 24 and int(tfix[3]) == 24, 'coupe ou vidage TFix non établis')
    base.dump(out / f'{label}.result.json', {'metrics': info, 'presentation': ev, 'plans': after,
                                            'pairs': list(map(int, counts.groups())), 'tfix': list(map(int, tfix.groups()))})
    print(label, ev['fresh'], 'fraîches', ev['feedback'], 'confirmées', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-authorized', action='store_true', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    base.require(out.parent == base.UP and not out.exists(), 'sortie inattendue')
    work = base.scratch()
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as lock1, (base.ROOT / 'build/chantier-nvidia/rtx.lock').open('rb') as lock2:
        for lock in (lock1, lock2):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir()
        for label in ROUTES:
            for name in ('kirari', 'trtexec', 'nvcc'):
                base.require(subprocess.run(['pgrep', '-x', name], stdout=subprocess.DEVNULL).returncode == 1,
                             f'processus concurrent {name}')
            exercise(out, work, label)


if __name__ == '__main__':
    main()
