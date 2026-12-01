"""Prévol CPU puis une collecte KR425 bornée sur la recette 1080p RC11."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from build_probe import HERE, MODULE, RC11, STOCK, require, sha
from read_trace import decode

sys.path.insert(0, str(HERE.parent))
import run_conf_reader_abba as bench  # noqa: E402

GPU = 'GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31'
DRIVER = '620.70.06'


def preflight(build):
    receipt = bench.load(build / 'receipt.json')
    require(receipt['commit'] == RC11 and receipt['gpu'] is False, 'preuve de construction RC11 absente')
    for name, digest in receipt['sha256'].items():
        require(sha(build / name) == digest, f'fichier sonde différent : {name}')
    stage = build / 'stage'
    require((stage / 'kirari').resolve() == stage / 'kirari', 'le lecteur doit trouver le module dans son stage')
    proof = bench.load(STOCK.parent / 'stage-proof.json')
    for group in ('binaries', 'vendor', 'models'):
        for name, row in proof[group].items():
            if name == MODULE.name:
                continue
            rel = Path('models', name) if group == 'models' else Path(name)
            require(sha(stage / rel) == (row if group == 'models' else row['sha256']), f'stage différent : {rel}')
    recipe, cache, state, plans, settings, _, fixture, _ = bench.seed_information()
    return stage, recipe, cache, state, plans, settings, fixture, receipt


def without_rife_verdicts(snapshot):
    return {path: digest for path, digest in snapshot.items() if not re.fullmatch(
        r'engines/rife-natif-[0-9a-f]{16}\.verdict', path)}


def verdict_path(identity):
    # Même FNV-1a que rife_native_verdict.cpp pour le verdict v3.
    value = 0xcbf29ce484222325
    for byte in ('kirari-rife-natif-verdict 3\n' + identity).encode():
        value = ((value ^ byte) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return f'engines/rife-natif-{value:016x}.verdict'


def run_once(out, stage, recipe, original, snapshot, plans, settings, fixture, receipt, *,
             desktop_diagnostic=False, shortlist=False):
    require(out.parent == HERE and out.name.startswith('trace-') and not out.exists(), 'sortie privée neuve requise')
    require(not shortlist or receipt.get('shortlist'), 'module sans table de présélection vérifiée')
    with ExitStack() as stack:
        for path in bench.LOCKS:
            lock = stack.enter_context(path.open('rb'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        nvidia = ['nvidia-smi', '-i', GPU, '--format=csv,noheader,nounits']
        gpu = subprocess.check_output([*nvidia, '--query-gpu=uuid,name,driver_version'], text=True).strip()
        require(gpu.split(', ') == [GPU, 'NVIDIA GeForce RTX 4070 Ti', DRIVER], 'RTX ou pilote différent')
        compute = subprocess.check_output([*nvidia, '--query-compute-apps=process_name'], text=True).splitlines()
        require(not compute or (desktop_diagnostic and all(name == '/usr/bin/kwin_wayland' for name in compute)),
                'contexte CUDA actif')
        out.mkdir()
        bench.save(out / 'identity.json', {'gpu': gpu, 'module': receipt, 'video': fixture['sha256'], 'plans': plans,
                                          'desktop_diagnostic': desktop_diagnostic, 'compute_before': compute,
                                          'shortlist_requested': shortlist})
        env = bench.player_environment(out)
        env.pop('LD_PRELOAD', None)
        env.update(LD_LIBRARY_PATH=str(stage), CUDA_VISIBLE_DEVICES=GPU, KIRARI_AB_RIFE_D1_CRD='0',
                   KIRARI_AB_RIFE425_TRACE_TILES='1', KIRARI_AB_RIFE425_SHORTLIST='1' if shortlist else '0')
        cache = Path(env['XDG_CACHE_HOME']) / 'kirari'
        cache.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['cp', '-a', '--reflink=always', str(original), str(cache)], check=True)
        require(bench.cache_snapshot(cache) == snapshot, 'clone cache différent')
        immutable = without_rife_verdicts(snapshot)
        for rel in snapshot.keys() - immutable.keys():
            (cache / rel).unlink()
        data = out / 'settings'
        data.mkdir()
        shutil.copyfile(bench.SEED / 'settings-warm/settings.toml', data / 'settings.toml')
        (data / 'play.toml').write_text(re.sub(r'^install_dir = .*$', f'install_dir = "{data / "moteurs"}"',
                                               settings, flags=re.M))
        argv = bench.reader_argv(recipe, stage, data, out / 'open', 2)
        bench.save(out / 'open.command.json', argv)
        status = None
        with (out / 'open.log').open('xb') as log:
            started = time.monotonic()
            try:
                proc = subprocess.run(['timeout', '--kill-after=10s', '120s', *argv], env=env, stdout=log,
                                      stderr=subprocess.STDOUT, check=False)
                status = proc.returncode
            finally:
                wall_time = time.monotonic() - started
                (out / 'open.exit').write_text(f'{status}\n')
        after = bench.cache_snapshot(cache)
        require(without_rife_verdicts(after) == immutable, 'plans, poids ou métadonnées modifiés')
        require(sha(stage / MODULE.name) == receipt['sha256'][f'stage/{MODULE.name}'], 'module privé changé')
        require(status == 0, f'lecteur exit {status}')
        raw = (out / 'open.log').read_bytes()
        log = raw.decode('utf-8', errors='replace')
        actual = set(re.findall(r'moteur en cache (aji-v3-[0-9a-f]{64}\.engine)', log))
        require(actual == set(plans) and 'plans en cache uniquement, constructeur désactivé' in log,
                'ensemble de plans chargés inattendu')
        require(f'backend tensorrt (NVIDIA GeForce RTX 4070 Ti) depuis stage/{MODULE.name}' in log and
                'RIFE fusionné chargé : 1920×1088, 5 blocs' in log, 'module ou route 1080p inattendus')
        report = decode(raw)
        bench.save(out / 'diagnostic.json', report)
        require(len(report['runs']) in ((1, 2) if shortlist else (1,)), 'nombre de réglages inattendu')
        trace = report['runs'][-1]
        require(trace['status'] == 'trial_ok' and trace['layers'] and len(trace['piece_sha256']) == 6 and
                (trace['model_width'], trace['model_height']) == (1920, 1088) and
                trace['tensorrt_headers_build'] == 63 and
                f'|{receipt["fingerprints"]["RIFE"]}|' in trace['verdict_identity'] and
                all(row['status'] != 'overflow' for row in trace['layers']),
                'trace incomplète ou identité CUDA/11.5 inattendue')
        verdicts = {path: after[path] for path in after.keys() - immutable.keys()}
        verdict_name = verdict_path(trace['verdict_identity'])
        require(set(verdicts) == {verdict_name}, 'verdict absent ou différent de la trace')
        shutil.copyfile(cache / verdict_name, out / 'verdict.txt')
        trial_seconds = [{'mode': mode, 'seconds': float(seconds)} for mode, seconds in re.findall(
            r'^KR425TIME\t(full|short)\t(\d+\.\d+)$', log, flags=re.MULTILINE)]
        if receipt.get('shortlist'):
            require(len(trial_seconds) == len(report['runs']), 'chronos de recherche incomplets')
        fallbacks = re.findall(r'^KR425S\tfallback\t([^\r\n]+)$', log, flags=re.MULTILINE)
        coverage = re.findall(r'^KR425S\tlayers\t([^\r\n]+)$', log, flags=re.MULTILINE)
        if len(report['runs']) == 2:
            require(fallbacks == ['chain'] and [trial['mode'] for trial in trial_seconds] == ['short', 'full'],
                    'repli exhaustif non attesté')
        bench.save(out / 'summary.json', {'layers': len(trace['layers']), 'verdict': verdicts,
                                         'desktop_diagnostic': desktop_diagnostic,
                                         'shortlist_requested': shortlist, 'trial_seconds': trial_seconds,
                                         'shortlist_coverage': coverage, 'fallbacks': fallbacks,
                                         'process_wall_seconds': wall_time,
                                         'native_retained': 'RIFE natif retenu (1920×1088' in log,
                                         'log_sha256': sha(out / 'open.log')})
        print(out / 'summary.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('--gpu', metavar='SORTIE', type=Path)
    parser.add_argument('--desktop-diagnostic', action='store_true',
                        help='autorise uniquement KWin pour relever les choix, sans qualification de performance')
    parser.add_argument('--shortlist', action='store_true', help='essaie la liste courte du module privé')
    args = parser.parse_args()
    if (args.desktop_diagnostic or args.shortlist) and not args.gpu:
        parser.error('--desktop-diagnostic et --shortlist exigent --gpu')
    state = preflight(args.build.resolve())
    if args.gpu:
        run_once(args.gpu.resolve(), *state, desktop_diagnostic=args.desktop_diagnostic, shortlist=args.shortlist)
    else:
        print(f'Prévol CPU OK : {len(state[4])} plans cache seuls, recette RIFE 1920×1088, {state[-1]["fingerprints"]}')
