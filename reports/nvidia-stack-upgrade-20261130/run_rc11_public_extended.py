#!/usr/bin/env python3
"""Rejeu fonctionnel court du paquet public RC11, avec plans archivés authentifiés."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
RC = UP / 'rc11-published-linux-smoke-20261130'
GPU = 'NVIDIA GeForce RTX 4070 Ti'
STAGE = UP / 'cert-exact-stage/stage'
CASES = {'sdr1080': ('combined-11.5', 'warm', 6),
         'hdr1080': ('combined-11.5', 'hdr-warm', 6),
         'drba4k': ('drba4k-fused-local-reader', 'warm', 2.5),
         'sdr1080-c48': ('combined-11.5', 'warm', 6),
         'sdr1080-cut-eof': ('combined-11.5', 'warm', 6)}
C48_MODEL = '2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx'
CUT_SOURCE = ROOT / 'build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv'
CUT_SOURCE_SHA = '00fc7e6ebbc4c45394b5d57b6937295fa51e68b44b087a75aae2e0be71bd050a'


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2)
        f.write('\n')


def scratch():
    p = Path((RC / 'scratch.txt').read_text().strip()).resolve()
    require(p.parent == Path('/dev/shm') and p.name.startswith('kirari-rc11-published.'), 'scratch RC inattendu')
    for row in (RC / 'executables.sha256').read_text().splitlines():
        digest, file = row.split(None, 1)
        q = Path(file)
        require(q.is_relative_to(p) and sha(q) == digest, 'binaire public différent')
    return p


def plan_hashes(folder):
    return {p.name: sha(p) for p in sorted(folder.glob('*.engine'))}


def prepare(out, work, label):
    folder, phase, seconds = CASES[label]
    old = UP / folder
    before = json.loads((old / f'{phase}.result.json').read_text())['cache_after']
    require(len(before) == (4 if label == 'drba4k' else 11), 'inventaire de plans inattendu')
    src = old / 'profil/.cache/kirari'
    profile = work / f'profile-extended-{label}'
    profile.mkdir()
    cache = profile / 'cache/kirari'
    engines = cache / 'engines'
    engines.mkdir(parents=True)
    for name, digest in before.items():
        p, receipt = src / 'engines' / name, src / 'engines' / (name + '.sha256')
        require(re.fullmatch(r'aji-v3-[0-9a-f]{64}\.engine', name) and sha(p) == digest and
                receipt.read_text().split()[0] == digest, f'plan archive différent : {name}')
        shutil.copy2(p, engines / name)
        shutil.copy2(receipt, engines / receipt.name)
    require(plan_hashes(engines) == before, 'copie des plans différente')
    for name in ('modeles', 'shaders.cache'):
        p = src / name
        if p.is_dir():
            shutil.copytree(p, cache / name)
        else:
            shutil.copy2(p, cache / name)
    verdicts = {}
    for p in (src / 'engines').glob('rife-natif-*.verdict'):
        shutil.copy2(p, engines / p.name)
        verdicts[p.name] = sha(p)
    settings = work / f'settings-extended-{label}'
    shutil.copytree(old / f'settings-{phase}', settings)
    play = settings / 'play.toml'
    text = play.read_text()
    text, n = re.subn(r'^install_dir = .+$', f'install_dir = {json.dumps(str(settings / "moteurs"))}', text, flags=re.MULTILINE)
    require(n == 1, 'chemin des moteurs non isolé')
    play.write_text(text)
    cfg = tomllib.loads(text)
    require(cfg['grade']['enabled'] == (label == 'hdr1080') and cfg['updates']['mode'] == 'never', 'grade ou updates inattendu')
    argv = json.loads((old / f'{phase}.command.json').read_text())['argv']
    require('--trt-cache-only' in argv and argv[0] == str(STAGE / 'kirari'), 'recette archive différente')
    source = Path(argv[2])
    source_hash = ('532a3d7cf0317910e26d95b32cf03f4f9ecbc7e9c48f5ad27d4502dfd367ae4c' if label == 'drba4k'
                   else json.loads((old / 'fixture.json').read_text())['sha256'])
    require(sha(source) == source_hash, 'fixture vidéo différente')
    if label == 'sdr1080-cut-eof':
        require(sha(CUT_SOURCE) == CUT_SOURCE_SHA, 'fixture coupe/EOF différente')
        argv[2], source_hash = str(CUT_SOURCE), CUT_SOURCE_SHA
    app = scratch() / 'app/kirari-linux-x64'
    argv[0] = str(app / 'kirari')
    c48_sha = None
    for i, token in enumerate(argv):
        if token.startswith('--model=') or token.startswith('--rife-model='):
            k, value = token.split('=', 1)
            p = Path(value)
            require(p.is_relative_to(STAGE), 'modèle archive inattendu')
            if label == 'sdr1080-c48' and k == '--model':
                p = p.with_name(C48_MODEL)
                c48_sha = sha(p)
                require(sha(app / p.relative_to(STAGE)) == c48_sha, 'poids C48 public différent')
            argv[i] = k + '=' + str(app / p.relative_to(STAGE))
        elif token.startswith('--seconds='):
            argv[i] = f'--seconds={seconds}'
        elif label == 'sdr1080-cut-eof' and token.startswith('--start='):
            argv[i] = '--start=0'
        elif label == 'sdr1080-cut-eof' and token.startswith('--rife='):
            argv[i] = '--rife=2'
        elif token.startswith('--data-dir='):
            argv[i] = f'--data-dir={settings}'
        elif token.startswith('--stats='):
            argv[i] = f'--stats={out / label}.tsv'
        elif token.startswith('--bench-out='):
            argv[i] = f'--bench-out={out / label}.toml'
    for name in ('tmp', 'config', 'data', 'state'):
        (profile / name).mkdir()
    receipt = {'source_sha256': source_hash, 'argv': argv, 'profile': str(profile),
               'plans': before, 'verdicts_at_copy': verdicts, 'grade': cfg['grade']['enabled']}
    if label == 'sdr1080-c48':
        require(c48_sha and not list((cache / 'modeles').glob('*Performance*')),
                'cache SPAN C48 déjà présent ou poids absent')
        receipt['span_model_sha256'] = c48_sha
    dump(out / f'{label}.command.json', receipt)


def run_case(out, work, label):
    receipt = json.loads((out / f'{label}.command.json').read_text())
    profile = Path(receipt['profile'])
    require(profile.is_relative_to(work) and not (out / f'{label}.log').exists(), 'profil/phase inattendus')
    engines = profile / 'cache/kirari/engines'
    require(plan_hashes(engines) == receipt['plans'], 'plans avant lecture différents')
    app = work / 'app/kirari-linux-x64'
    env = {**os.environ, 'HOME': str(profile), 'TMPDIR': str(profile / 'tmp'), 'TMP': str(profile / 'tmp'),
           'TEMP': str(profile / 'tmp'), 'XDG_DATA_HOME': str(profile / 'data'), 'XDG_CONFIG_HOME': str(profile / 'config'),
           'XDG_CACHE_HOME': str(profile / 'cache'), 'XDG_STATE_HOME': str(profile / 'state'),
           'LD_LIBRARY_PATH': f'{app / "lib"}:{work / "module"}', 'SDL_VIDEODRIVER': 'wayland', 'KIRARI_AB_RIFE_D1_CRD': '0'}
    env.pop('LD_PRELOAD', None)
    argv = receipt['argv']
    require(argv[0] == str(app / 'kirari') and '--trt-cache-only' in argv, 'recette publique inattendue')
    with (out / f'{label}.log').open('x') as f:
        try:
            rc = subprocess.run(argv, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=90).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    (out / f'{label}.exit').write_text(f'{rc}\n')
    validate_case(out, work, label)


def validate_case(out, work, label):
    receipt = json.loads((out / f'{label}.command.json').read_text())
    profile = Path(receipt['profile'])
    require(profile.is_relative_to(work) and not (out / f'{label}.result.json').exists(), 'reçu/profil inattendus')
    engines = profile / 'cache/kirari/engines'
    rc = int((out / f'{label}.exit').read_text())
    after = plan_hashes(engines)
    require(after == receipt['plans'] and rc == 0, f'{label} : plans altérés ou lecteur exit {rc}')
    log = (out / f'{label}.log').read_text()
    # Le grade HDR construit sa table LUT ; ce n'est pas le constructeur TensorRT.
    require(f'TensorRT 110500 sur {GPU}' in log and 'construction de aji-v3-' not in log and
            'plans en cache uniquement, constructeur désactivé' in log and
            not re.search(r'DeviceLost|RIFE à la place|lecture sans elle', log, re.IGNORECASE), f'{label} : mauvaise route')
    d = tomllib.loads((out / f'{label}.toml').read_text())
    require(d['engine'] == 'tensorrt' and d['gpu'] == GPU and d['new_frames'] > 0, 'lecture non confirmée')
    if label == 'drba4k':
        require('DistilDRBA fusionné chargé : 3840×2176' in log and d['work_height'] == 2160, 'DRBA 4K non confirmé')
    else:
        require(d['span_variant'] == 'FP16 native' and d['rife_model'] == 'rife_v4.25.onnx' and
                'stabilisation temporelle light fusionnée' in log and 'RIFE fusionné chargé' in log,
                'chaîne SPAN/TFix/RIFE non confirmée')
        if label == 'sdr1080-c48':
            model = Path(next(a.split('=', 1)[1] for a in receipt['argv'] if a.startswith('--model=')))
            require(model.name == C48_MODEL and sha(model) == receipt['span_model_sha256'] and
                    f'moteur SPAN FP16 native {model.stem}-fp16c-' in log and
                    bool(list((profile / 'cache/kirari/modeles').glob(f'{model.stem}-fp16c-*.span8'))),
                    'poids C48 ou conversion native non confirmés')
        if label == 'hdr1080':
            require('HDR10 output (PQ BT.2020) · HDR · grade' in log and 'grade avant le warp :' in log,
                    'HDR/grade non confirmé')
    sys.path.insert(0, str(ROOT / 'tools/bench'))
    from nvidia_ablation_e2e import presentation_evidence
    ev = presentation_evidence(str(out / label))
    require(not ev['validation'], 'présentation Wayland invalide')
    if label == 'sdr1080-cut-eof':
        require(sha(Path(receipt['argv'][2])) == CUT_SOURCE_SHA and '--rife=2' in receipt['argv'] and
                '--start=0' in receipt['argv'], 'fixture ou mode coupe/EOF différent')
        cut = re.search(r'RIFE ×2 : (\d+) paires, (\d+) interpolées, (\d+) coupes de scène', log)
        require(cut and int(cut[3]) >= 1, 'coupe non détectée')
        require(ev['first_pts_us'] <= 1000 and 958000 <= ev['last_pts_us'] <= 960000,
                'première/dernière image de la source courte absentes')
    dump(out / f'{label}.result.json', {'fresh': d['new_frames'], 'dropped': d['dropped'], 'missing': d['missing'],
                                        'presentation': ev, 'plans': after, 'grade': receipt['grade'],
                                        'scope': 'rejeu fonctionnel exact paquet public, cache chaud, bureau actif'})
    print(label, d['new_frames'], 'fraîches,', ev['feedback'], 'confirmées', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--local-authorized', action='store_true')
    p.add_argument('--verify-existing', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--case', choices=CASES, action='append')
    a = p.parse_args()
    require(sum((a.prepare_only, a.local_authorized, a.verify_existing)) == 1 and
            a.out.resolve().parent == UP, 'mode/dossier inattendus')
    out, work = a.out.resolve(), scratch()
    labels = a.case or ['sdr1080', 'hdr1080', 'drba4k']
    if a.prepare_only:
        require(not out.exists(), 'sortie déjà présente')
        out.mkdir()
        for label in labels:
            prepare(out, work, label)
        return
    if a.verify_existing:
        for label in labels:
            validate_case(out, work, label)
        return
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a1, (ROOT / 'build/chantier-nvidia/rtx.lock').open('rb') as a2:
        for lock in (a1, a2):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for label in labels:
            for name in ('kirari', 'trtexec', 'nvcc'):
                require(subprocess.run(['pgrep', '-x', name], stdout=subprocess.DEVNULL).returncode == 1,
                        f'processus concurrent : {name}')
            run_case(out, work, label)


if __name__ == '__main__':
    main()
