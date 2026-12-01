"""Diagnostic stock A0 seul : réutilise un clone vierge, jamais de B ni de Nsight."""

import argparse
import fcntl
from functools import partial
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys


sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('activation_pilot', Path(__file__).with_name('run-rife-crd-activation.py'))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
OUT = P.UP / 'crd-activation-425-pilot'
TAG = 'A0-stock-seul'
FLOOR = 5 * 1024**3 // 2
MAX_NEW = 64 * P.MIB
MAX_FILE = 32 * P.MIB
ORIGINAL_REFUSAL = {'status': 'inconcluant', 'reason': 'réserve disque du pilote insuffisante'}


def free_guard(out, base):
    growth = max(0, P.apparent_size(out) - base)
    P.require(growth <= MAX_NEW, 'budget A0 supplémentaire de 64 Mio dépassé')
    P.require(shutil.disk_usage(out).free >= FLOOR + MAX_NEW - growth, 'réserve A0 (2,5 Gio + marge restante) insuffisante')


def stock_command(argv, env):
    P.require(argv[:2] == [str(P.STAGE / 'kirari'), 'play'] and env.get('KIRARI_AB_RIFE_D1_CRD') == '0' and
              '--trt-cache-only' in argv and '--seconds=5' in argv, 'commande non stock A0 interdite')


def pristine(out, manifest):
    P.require(out.is_dir() and not out.is_symlink(), 'clone privé initial absent')
    seed, refusal = out / 'seed-proof.json', out / 'refusal.json'
    P.require(seed.is_file() and not seed.is_symlink() and refusal.is_file() and not refusal.is_symlink(),
              'preuves initiales absentes')
    P.require(json.loads(seed.read_text()) == manifest and json.loads(refusal.read_text()) == ORIGINAL_REFUSAL,
              'le clone ne correspond pas au pilote refusé avant A0')
    paths = list(out.rglob('*'))
    P.require(all(not p.is_symlink() for p in paths), 'lien inattendu dans le clone')
    expected = {seed, refusal, *(out / P.CACHE / name for key in manifest['plans'] for name in (key, key + '.sha256'))}
    P.require({p for p in paths if p.is_file()} == expected and not list(out.rglob('*.verdict')),
              'verdict ou fichier inattendu ; aucun écrasement autorisé')
    P.verify_plans(out / P.CACHE, manifest['plans'])
    return {p: P.REF.sha(p) for p in (seed, refusal)}


def run(out, manifest):
    with P.LOCKS[0].open('rb') as lock1, P.LOCKS[1].open('rb') as lock2:
        fcntl.flock(lock1, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock2, fcntl.LOCK_EX | fcntl.LOCK_NB)
        P.guard()
        preserved = pristine(out, manifest)
        base = P.apparent_size(out)
        guard = partial(free_guard, base=base)
        guard(out)
        subprocess.run([sys.executable, '-B', str(P.REPORT / 'stage-crd-exact.py'), '--closure', '--verify',
                        str(P.CANDIDATE)], check=True, timeout=120)
        for path, key in ((P.REF.VIDEO, 'sha256'), (P.STAGE / 'models/onnx' / P.REF.SPAN, 'span_sha256'),
                          (P.STAGE / 'models/rife' / P.REF.RIFE, 'rife_sha256')):
            P.frozen(path, manifest['fixture'][key])
        P.require(P.require_local_gpu() == manifest['gpu_uuid'], 'UUID changé avant lancement')
        stamp = P.immutable_inputs()
        combine = P.load('lecture_combinee', P.ROOT / 'build/chantier-nvidia/lecture-combinee.py')

        def stock_only(argv, log, env, seconds):
            stock_command(argv, env)
            P.limited(argv, log, env, seconds, size_guard=guard, file_budget=MAX_FILE)

        actual = P.phase(out, out / P.CACHE, manifest['plans'], combine, TAG, '0', False,
                         space_guard=guard, runner=stock_only)
        P.require(actual['fresh_native_verdict'] and not actual['crd_log'], 'verdict frais absent ou CRD actif en A0')
        P.require(P.immutable_inputs() == stamp, 'vidéo/poids/stage modifiés durant A0')
        P.verify_plans(P.SEED / P.CACHE, manifest['plans'])
        for path, sha in preserved.items():
            P.frozen(path, sha)
        route = actual['verdict']
        status = 'non-eligible-stock' if route['staged'] or not route['fused_end'] else 'stock-large-declare-sans-trace'
        P.record(out / (TAG + '.summary.json'), {
            'status': status, 'B_executed': False, 'nsys_executed': False,
            'activation_crd_proven': False, 'verdict': route, 'new_frames': actual['new_frames'],
            'apparent_growth_bytes': max(0, P.apparent_size(out) - base),
        })
        guard(out)
        print(status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--validate-only', action='store_true')
    mode.add_argument('--local-authorized', action='store_true')
    args = parser.parse_args()
    manifest = P.plan_manifest()
    if args.validate_only:
        pristine(OUT, manifest)
        free_guard(OUT, P.apparent_size(OUT))
        print('CPU : 11 plans clonés authentifiés, aucun verdict, réserve A0 validée ; aucun GPU lancé.')
    else:
        run(OUT, manifest)


if __name__ == '__main__':
    main()
