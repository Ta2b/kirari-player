#!/usr/bin/env python3
"""Couverture RC11 publique 1080p : RIFE Lite et DRBA, vraie construction locale puis chaud."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import tomllib

import run_rc11_public_extended as base


MODES = {'rife-lite': ('rife', 'RIFE fusionné chargé'), 'drba': ('drba', 'DistilDRBA fusionné chargé')}
ORIGINAL = base.UP / 'combined-11.5'


def prepare(out, work):
    base.require(not out.exists(), 'sortie existante')
    out.mkdir()
    archive = json.loads((ORIGINAL / 'warm.result.json').read_text())['cache_after']
    base.require(len(archive) == 11, 'témoin cache différent')
    src = ORIGINAL / 'profil/.cache/kirari'
    old = json.loads((ORIGINAL / 'warm.command.json').read_text())['argv']
    source = Path(old[2])
    source_sha = json.loads((ORIGINAL / 'fixture.json').read_text())['sha256']
    base.require(base.sha(source) == source_sha, 'fixture différente')
    app = work / 'app/kirari-linux-x64'
    module = work / 'module/kirari_backend_tensorrt.so'
    builder = base.STAGE / 'trtexec'
    base.require(builder.is_file(), 'constructeur officiel local absent')
    assets = {p.name: {'path': str(p.resolve()), 'sha256': base.sha(p)}
              for p in base.STAGE.iterdir() if p.name == 'trtexec' or p.name.startswith('libnv')}
    base.require('trtexec' in assets and 'libnvinfer.so.11' in assets, 'pile incomplète')
    base.dump(out / 'receipt.json', {'cache_source': str(src), 'cache_hashes': archive,
                                    'source': str(source), 'source_sha256': source_sha,
                                    'app': str(app), 'module': str(module), 'module_sha256': base.sha(module),
                                    'builder_assets': assets, 'grade': False, 'temporalfix': 'light'})


def profile_for(work, receipt, label, out):
    profile = work / f'profile-{out.name}-{label}'
    profile.mkdir()
    for part in ('cache', 'config', 'data', 'state', 'tmp', 'settings', 'bin'):
        (profile / part).mkdir()
    # Copie privée du paquet : le catalogue cherche à côté de l'application, pas uniquement dans LD_LIBRARY_PATH.
    # Ne pas modifier le paquet RC11 déjà authentifié ni son lien vers son module original.
    app = Path(receipt['app'])
    for item in app.iterdir():
        if item.name == 'kirari':
            os.link(item, profile / 'bin/kirari')
        elif item.name not in ('kirari_backend_tensorrt.so', 'trtexec') and item.name not in receipt['builder_assets']:
            (profile / 'bin' / item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
    source_module = Path(receipt['module'])
    target_module = profile / 'bin' / source_module.name
    shutil.copy2(source_module, target_module)
    base.require(base.sha(target_module) == receipt['module_sha256'], 'module public différent')
    for name, record in receipt['builder_assets'].items():
        path = Path(record['path'])
        base.require(base.sha(path) == record['sha256'], 'actif constructeur différent')
        (profile / 'bin' / name).symlink_to(path)
    cache = profile / 'cache/kirari'
    engines = cache / 'engines'
    engines.mkdir(parents=True)
    src = Path(receipt['cache_source'])
    for name, digest in receipt['cache_hashes'].items():
        plan = src / 'engines' / name
        proof = plan.with_name(plan.name + '.sha256')
        base.require(base.sha(plan) == digest and proof.read_text().split()[0] == digest, 'plan témoin non authentifié')
        shutil.copy2(plan, engines / name)
        shutil.copy2(proof, engines / proof.name)
    for name in ('modeles', 'shaders.cache'):
        p = src / name
        if p.is_dir():
            shutil.copytree(p, cache / name)
        elif p.is_file():
            shutil.copy2(p, cache / name)
    text = (ORIGINAL / 'settings-warm/play.toml').read_text()
    text, n = re.subn(r'^install_dir = .+$', f'install_dir = {json.dumps(str(profile / "settings/moteurs"))}', text,
                      flags=re.MULTILINE)
    base.require(n == 1 and not tomllib.loads(text)['grade']['enabled'], 'paramètres différents')
    (profile / 'settings/play.toml').write_text(text)
    shutil.copy2(ORIGINAL / 'settings-warm/settings.toml', profile / 'settings/settings.toml')
    settings = tomllib.loads((profile / 'settings/settings.toml').read_text())
    base.require(settings['engines']['preferred'] == {'upscale': 'tensorrt', 'interpolate': 'tensorrt'},
                 'préférence TensorRT absente')
    return profile


def phase_name(label, warm, factor='2', seconds=6):
    name = label + ('-warm' if warm else '-cold')
    if factor != '2':
        name += '-x' + factor.replace('.', 'p')
    return name if seconds == 6 else name + f'-s{seconds}'


def command(out, receipt, profile, label, warm, factor='2', seconds=6):
    mode, _ = MODES[label]
    app = Path(receipt['app'])
    span = app / 'models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx'
    rife = app / 'models/rife/rife_v4.22_lite.onnx'
    for p in (span, rife):
        base.require(base.sha(p) == base.sha(base.STAGE / p.relative_to(app)), 'modèle publié différent')
    phase = phase_name(label, warm, factor, seconds)
    argv = [str(profile / 'bin/kirari'), 'play', receipt['source'], '--debug', '--mute', '--no-resume',
            '--present=wayland', '--window=1280x720', f'--seconds={seconds}', '--start=220', '--work-height=1080',
            '--span-native', '--no-scene-map', '--sdr', f'--motion={mode}', f'--rife={factor}',
            f'--model={span}', f'--rife-model={rife}', f'--data-dir={profile / "settings"}',
            f'--stats={out / phase}.tsv', f'--bench-out={out / phase}.toml']
    if warm:
        argv.append('--trt-cache-only')
    return phase, argv


def validate_phase(out, receipt, profile, label, warm, factor='2', seconds=6):
    phase = phase_name(label, warm, factor, seconds)
    rc = int((out / f'{phase}.exit').read_text())
    base.require(rc == 0 and (out / f'{phase}.toml').is_file(), f'{phase} exit {rc} ou reçu absent')
    command_receipt = json.loads((out / f'{phase}.command.json').read_text())
    base.require(Path(command_receipt['profile']) == profile and
                 command_receipt['argv'][0] == str(profile / 'bin/kirari') and
                 f'--rife={factor}' in command_receipt['argv'] and f'--seconds={seconds}' in command_receipt['argv'],
                 'lecteur/profil ou cadence différent')
    base.require(base.sha(profile / 'bin/kirari_backend_tensorrt.so') == receipt['module_sha256'], 'module différent')
    before = command_receipt['plans_before']
    log = (out / f'{phase}.log').read_text()
    data = tomllib.loads((out / f'{phase}.toml').read_text())
    after = base.plan_hashes(profile / 'cache/kirari/engines')
    base.require(data['engine'] == 'tensorrt' and data['gpu'] == base.GPU and data['work_height'] == 1080 and
                 data['new_frames'] > 0 and data['span_variant'] == 'FP16 native' and
                 'stabilisation temporelle light fusionnée' in log and MODES[label][1] in log and
                 'backend tensorrt (NVIDIA GeForce RTX 4070 Ti) depuis bin/kirari_backend_tensorrt.so' in log,
                 'chaîne attendue non confirmée')
    base.require(('TensorRT 110500 sur' in log or 'TensorRT 11.5' in log) and
                 (after == before if warm else len(after) > len(before)) and
                 all(after.get(k) == v for k, v in before.items()), 'cache ou pile différents')
    if warm:
        base.require('constructeur désactivé' in log and ' : construction de aji-v3-' not in log,
                     'construction inattendue en cache seul')
    sys.path.insert(0, str(base.ROOT / 'tools/bench'))
    from nvidia_ablation_e2e import presentation_evidence
    ev = presentation_evidence(str(out / phase))
    base.require(not ev['validation'], 'présentation invalide')
    result = {'metrics': data, 'presentation': ev, 'plans': after,
              'scope': 'rejeu 1080p public, bureau actif, fonctionnel/diagnostic'}
    result_path = out / f'{phase}.result.json'
    if result_path.is_file():
        base.require(json.loads(result_path.read_text()) == result, 'reçu existant différent')
    else:
        base.dump(result_path, result)
    print(phase, data['new_frames'], ev['feedback'], flush=True)


def exercise(out, work, label, resume_warm=False, factor=None, seconds=6):
    receipt = json.loads((out / 'receipt.json').read_text())
    base.require(base.sha(Path(receipt['source'])) == receipt['source_sha256'], 'vidéo différente')
    if resume_warm or factor:
        profile = Path(json.loads((out / f'{label}-cold.command.json').read_text())['profile'])
        base.require(profile == work / f'profile-{out.name}-{label}' and profile.is_dir(), 'profil à reprendre différent')
        validate_phase(out, receipt, profile, label, bool(factor))
    else:
        profile = profile_for(work, receipt, label, out)
    env = {**os.environ, 'HOME': str(profile), 'TMPDIR': str(profile / 'tmp'), 'TMP': str(profile / 'tmp'),
           'TEMP': str(profile / 'tmp'), 'XDG_DATA_HOME': str(profile / 'data'),
           'XDG_CONFIG_HOME': str(profile / 'config'), 'XDG_CACHE_HOME': str(profile / 'cache'),
           'XDG_STATE_HOME': str(profile / 'state'),
           'LD_LIBRARY_PATH': f'{profile / "bin/lib"}:{profile / "bin"}',
           'SDL_VIDEODRIVER': 'wayland'}
    env.pop('LD_PRELOAD', None)
    engines = profile / 'cache/kirari/engines'
    for warm in ((True,) if resume_warm or factor else (False, True)):
        phase, argv = command(out, receipt, profile, label, warm, factor or '2', seconds)
        before = base.plan_hashes(engines)
        base.dump(out / f'{phase}.command.json', {'argv': argv, 'profile': str(profile), 'plans_before': before})
        for name in ('kirari', 'trtexec', 'nvcc'):
            base.require(subprocess.run(['pgrep', '-x', name], stdout=subprocess.DEVNULL).returncode == 1,
                         f'processus concurrent {name}')
        log_path = out / f'{phase}.log'
        wrong_route = False
        with log_path.open('x') as log:
            child = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
            end = time.monotonic() + (max(90, seconds + 30) if warm else 480)
            route_checked = False
            while child.poll() is None and time.monotonic() < end:
                if not route_checked:
                    text = log_path.read_text()
                    if re.search(r'\[app\] \[info\] backend vulkan ', text):
                        wrong_route = True
                        child.terminate()
                        break
                    route_checked = bool(re.search(r'\[app\] \[info\] backend tensorrt ', text))
                time.sleep(.25)
            timed_out = child.poll() is None and not wrong_route and time.monotonic() >= end
            if timed_out:
                child.terminate()
            try:
                rc = child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                rc = 124
            if timed_out:
                rc = 124
            elif wrong_route:
                rc = 125
        (out / f'{phase}.exit').write_text(f'{rc}\n')
        validate_phase(out, receipt, profile, label, warm, factor or '2', seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--local-authorized', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--case', choices=MODES, action='append')
    p.add_argument('--resume-warm', action='store_true', help='valider le froid déjà terminé sans le rejouer')
    p.add_argument('--warm-factor', choices=('2.5', '5', '7'), help='nouvelle cadence sur un cache 1080p déjà qualifié')
    p.add_argument('--warm-seconds', type=int, choices=(6, 30, 45), default=6)
    a = p.parse_args()
    out = a.out.resolve()
    base.require(out.parent == base.UP, 'sortie hors chantier')
    work = base.scratch()
    if a.prepare_only:
        base.require(not a.resume_warm and not a.warm_factor and a.warm_seconds == 6, 'mode reprise incompatible')
        prepare(out, work)
    else:
        base.require(not (a.resume_warm and a.warm_factor) and
                     (not (a.resume_warm or a.warm_factor) or len(a.case or []) == 1) and
                     (a.warm_seconds == 6 or bool(a.warm_factor)), 'une seule reprise warm permise')
        with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1, (base.ROOT / 'build/chantier-nvidia/rtx.lock').open('rb') as l2:
            for lock in (l1, l2):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for label in a.case or list(MODES):
                exercise(out, work, label, a.resume_warm, a.warm_factor, a.warm_seconds)


if __name__ == '__main__':
    main()
