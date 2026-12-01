"""Vrai lecteur Vulkan privé 1080p : témoin SPAN+RIFE, puis +TFix S1, caches chauds authentifiés."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import tempfile
import time
import tomllib

import qualify_reader as q
from nvidia_ablation_e2e import presentation_evidence
from lecture import generation


PUBLIC = q.up / 'rc11-published-vulkan-portable-witness-v1'
ANCHOR = q.up / 'rc11-public-vulkan-rife-lite-v1/receipt.json'
NO_SPAN = q.job / 'gpu-reader-no-span-v2'
RECIPE = q.up / 'combined-11.5/settings-warm/play.toml'
SOURCE_SHA = 'ddc246d71ef9b54dddce34414fd92d06797f930137bef7064bbb949bc4f2ec38'
T_FIX = ('stabilisation temporelle light fusionnée : temporalfix_s1_v1.1_op18_fp16.onnx '
         'en 1920x1080, réseau à demi-taille')
ROUTE = ('RIFE ×2 · rife_v4.25 · SPAN ×2 · '
         '2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16 FP16 · vulkan · 1920x1080 → 3840x2160')
GUARDS = {'min_feedback': 0.90, 'first_pts_us': 219970000, 'min_media_span_us': 5900000,
          'max_last_pts_us': 226100000, 'max_display_lost': 0, 'min_motion_passes': 1,
          'min_tfix_passes': 1, 'real_time_goal_fps': 48, 'scope': 'fonctionnel seul ; pertes GPU/débit descriptifs'}
SCRATCH_BUDGET = 150*1024**2


def compilation_caches(stock):
    """Même appareil/pilote, vraies données compilées du témoin (pas de plans ou d'autotune)."""
    v1 = q.job/'gpu-reader-combined-v1'
    identity = json.loads((v1/'identity.json').read_text())
    cold = Path(identity['ram'])/'profil/.cache'
    q.check(cold.is_relative_to('/dev/shm') and q.plans(cold/'kirari/engines') == identity['plans_before'],
            'plans du premier timeout non inchangés')
    driver = 'NVIDIA 620.70.06), Vulkan 1.4, UUID 734b8f770247bd1e82eb5a94bb031e31'
    q.check(driver in (PUBLIC/'warm-x2.log').read_text() and driver in (v1/'off.log').read_text(),
            'appareil/pilote différent')
    pipeline = Path('kirari/engines/vulkan/pipelines-10de-2782.bin')
    renderer = Path('kirari/shaders.cache')
    gl = Path('nvidia/GLCache/e2fac26bce7e17befdff66145536420d/7229644d431261a1/addc2bc6d4382503')
    paths = (pipeline, renderer, gl.with_suffix('.bin'), gl.with_suffix('.toc'))
    # Reproduire la validation du fichier seal_pipeline_cache : entête + FNV1a64.
    data = (stock/pipeline).read_bytes()
    empty = (cold/pipeline).read_bytes()
    q.check(len(data) > 1024**2 and len(empty) == 44 and data[:32] == empty[:32] and
            struct.unpack_from('<IIII', data) == (32, 1, 0x10de, 0x2782), 'entête/UUID du pipeline différent')
    checksum = 14695981039346656037
    for byte in data[:-8]:
        checksum = ((checksum ^ byte) * 1099511628211) & ((1<<64)-1)
    q.check(checksum == int.from_bytes(data[-8:], 'little'), 'somme du pipeline invalide')
    result = {}
    evidence = {}
    for rel in paths:
        p, c = stock/rel, cold/rel
        q.check(p.is_file() and c.is_file() and not p.is_symlink() and not c.is_symlink() and
                p.stat().st_size > c.stat().st_size, f'pas de cache chaud stock : {rel}')
        result[str(rel)] = {'path': str(p), 'sha256': q.sha(p), 'bytes': p.stat().st_size}
        evidence[str(rel)] = {'sha256': q.sha(c), 'bytes': c.stat().st_size, 'mtime_ns': c.stat().st_mtime_ns}
    q.check(sum(x['bytes'] for x in result.values()) < 64*1024**2, 'budget compilation')
    return result, {'driver_identity': driver, 'pipeline_header_hex': data[:32].hex(),
                    'v1': evidence, 'plans_v1_unchanged': True, 'timeout_v1': 90,
                    'scope': 'cache de pipeline, shaders de rendu, GLCache pilote déjà compilés ; aucun autotune copié'}


def preflight(seed_compilation=False):
    rec = q.preflight()
    witness = json.loads((PUBLIC / 'receipt.json').read_text())
    anchor = json.loads(ANCHOR.read_text())
    old = json.loads((PUBLIC / 'warm-x2.result.json').read_text())
    q.check(witness['source_sha256'] == SOURCE_SHA and q.sha(q.SOURCE) == SOURCE_SHA,
            'fixture vidéo différente')
    q.check(witness['grade'] is False and witness['temporalfix'] == 'off' and
            old['metrics']['engine'] == 'vulkan' and not old['presentation']['validation'], 'témoin public non qualifié')
    stock = Path(witness['profile']) / 'cache'
    q.check(stock.is_relative_to('/dev/shm'), 'cache témoin hors RAM')
    fixed = anchor['fixed_cache']
    q.check(len(fixed) == 2 and all(name.startswith('kirari/engines/vulkan/') for name in fixed), 'inventaire stock')
    seeds = {}
    for name, digest in fixed.items():
        p = stock / name
        q.check(p.is_file() and q.sha(p) == digest, f'plan stock non authentifié : {name}')
        seeds[name.removeprefix('kirari/engines/')] = {'path': str(p), 'sha256': digest, 'bytes': p.stat().st_size}
    no_span = json.loads((NO_SPAN / 'offline-revalidation.json').read_text())
    identity = json.loads((NO_SPAN / 'identity.json').read_text())
    q.check(no_span['functional_complete'] and no_span['cache']['warm_no_build_log'] and
            identity['diagnostic'] == rec['diagnostic_reader']['sha256'], 'témoin tuned non qualifié')
    tuned = Path(identity['ram']) / 'profil/.cache/kirari/engines'
    q.check(tuned.is_relative_to('/dev/shm'), 'cache tuned hors RAM')
    for name, info in no_span['cache']['after'].items():
        q.check(name.startswith('vulkan/') and 'private3-tuned' in name, 'clé TFix inattendue')
        p = tuned / name
        q.check(p.is_file() and q.sha(p) == info['sha256_after'] and p.stat().st_size == info['bytes'], 'plan tuned modifié')
        seeds[name] = {'path': str(p), 'sha256': info['sha256_after'], 'bytes': info['bytes']}
    q.check(len(seeds) == 7 and sum(i['bytes'] for i in seeds.values()) < 40 * 1024**2, 'budget cache')
    models = {}
    for flag, name in witness['models'].items():
        public_path = Path(name)
        relative = public_path.relative_to(Path(witness['commands']['warm-x2'][0]).parent)
        local = q.stage / relative
        digest = q.sha(public_path)
        q.check(q.sha(local) == digest, f'modèle public différent : {flag}')
        models[flag] = {'relative': str(relative), 'sha256': digest}
    prior = old['presentation']
    seed, attribution = compilation_caches(stock) if seed_compilation else ({}, {})
    return rec, {'module': rec['outputs']['kirari_backend_vulkan.so']['sha256'],
                 'reader': rec['diagnostic_reader']['sha256'], 'source_sha256': SOURCE_SHA,
                 'models': models, 'tfix_model_sha256': q.MODEL_SHA, 'seed_plans': seeds,
                 'recipe_template_sha256': q.sha(RECIPE), 'guards': GUARDS, 'public_reference': {
                     k: prior[k] for k in ('fresh', 'feedback', 'first_pts_us', 'media_span_us', 'visible_fps', 'missing')},
                 'compilation_cache': seed, 'compilation_cache_attribution': attribution,
                 'tfix_seed_provenance': 'SHA après no-SPAN + reçu offline ; ancien SHA avant injection non conservé'}


def settings(folder, enabled):
    q.configuration(folder, 'vulkan')
    text = RECIPE.read_text()
    text, n = re.subn(r'^install_dir = .+$', f'install_dir = {json.dumps(str(folder / "moteurs"))}', text, flags=re.M)
    q.check(n == 1, 'install_dir manquant')
    if not enabled:
        text, n = re.subn(r'^temporal_fix = "light"$', 'temporal_fix = "off"', text, flags=re.M)
        q.check(n == 1, 'réglage TFix inattendu')
    (folder / 'play.toml').write_text(text)
    t = tomllib.loads(text)
    q.check(t['image']['upscale'] and t['image']['span_precision'] == 'balanced' and
            t['image']['temporal_fix'] == ('light' if enabled else 'off') and not t['image']['temporal_fix_full'] and
            not t['grade']['enabled'] and t['interpolation']['span_order'] == 'after' and
            not t['interpolation']['motion_720p'] and t['updates']['mode'] == 'never', 'réglages non conformes')


def validate(out, label, enabled):
    log = (out / f'{label}.log').read_text(errors='strict')
    ev = presentation_evidence(str(out / label))
    q.check(not ev['validation'] and ev['coverage'] >= GUARDS['min_feedback'] and
            ev['first_pts_us'] == GUARDS['first_pts_us'] and ev['media_span_us'] >= GUARDS['min_media_span_us'] and
            ev['last_pts_us'] <= GUARDS['max_last_pts_us'], 'PTS/présentation insuffisants')
    q.check('backend Vulkan : NVIDIA GeForce RTX 4070 Ti' in log and ROUTE in log and 'SDR output' in log and
            'profil GPU · grade HDR' not in log and 'TensorRT 11.5 : bibliothèque chargée' not in log,
            'route/grade/sortie inattendue')
    q.check(not any(x in log for x in (q.MARK, q.REOPEN, q.SKIP, 'SPAN refusé après la préparation', 'lecture sans elle',
                                     'RIFE à la place', 'repli Vulkan', 'construit en ')), 'refus/repli/reconstruction')
    motion = re.findall(r'RIFE ×2 : (\d+) paires, (\d+) interpolées', log)
    span = re.findall(r'profil GPU : moteur 3×1080×1920 · (\d+) mesures', log)
    present = re.findall(r'présentation : niveau wayland, (\d+) présentées, (\d+) revenues \((\d+) écartées\), (\d+) perdues', log)
    q.check(len(motion) == 1 and int(motion[0][1]) >= GUARDS['min_motion_passes'] and
            len(span) == 1 and int(span[0]) > 0 and len(present) == 1 and
            int(present[0][3]) <= GUARDS['max_display_lost'], 'compteurs d’exécution/presentation')
    tfix = re.findall(r'stabilisation temporelle : (\d+) passes, (\d+) reflétées à un bord, (\d+) ingestions brutes encodées une fois', log)
    if enabled:
        q.check(T_FIX in log and len(tfix) == 1 and int(tfix[0][0]) >= GUARDS['min_tfix_passes'] and
                int(tfix[0][2]) >= int(tfix[0][0]), 'TFix privé non exécuté')
    else:
        q.check(T_FIX not in log and not tfix, 'témoin TFix OFF non respecté')
    cadence = re.findall(r'pertes de l.affichage (\d+).*?pertes du GPU (\d+)', log)
    q.check(len(cadence) == 1, 'compteurs de cadence absents')
    return {'presentation': ev, 'motion_counts': list(map(int, motion[0])), 'span_count': int(span[0]),
            'tfix_counts': list(map(int, tfix[0])) if tfix else None, 'cadence_losses': list(map(int, cadence[0])),
            'stage_logs': re.findall(r'profil GPU : ([^\n]+)', log)}


def scratch_bound(path):
    total = 0
    for p in path.rglob('*'):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except FileNotFoundError:
            pass  # renommage atomique du cache en cours ; prochain contrôle
    q.check(total <= SCRATCH_BUDGET, 'scratch privé >150 Mio')
    return total


def play_disk_bounded(argv, log, env, scratch):
    """Même timeout/stall que lecture.run + garde du scratch privé toutes les 0,5 s."""
    watch = Path(env['XDG_CACHE_HOME'])/'kirari/present-stall.txt'
    original = generation(watch)
    deadline = time.monotonic()+90
    with log.open('xb') as f, subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT,
                                                env=env, start_new_session=True) as proc:
        try:
            while True:
                scratch_bound(scratch)
                q.check(time.monotonic()<deadline, 'délai de 90 s dépassé')
                current = generation(watch)
                q.check(current is None or current == original, 'blocage de présentation signalé par le lecteur')
                try:
                    rc = proc.wait(timeout=min(0.5, max(0.01, deadline-time.monotonic())))
                    q.check(rc==0, f'lecteur exit {rc}')
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


def gpu(out, rec, contract, disk_scratch=False):
    q.check(out.parent == q.job and not out.exists(), 'nouvelle sortie locale attendue')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a, (q.root/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a, b):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir()
        q.dump(out/'contract.json', contract)
        q.graphics_preflight(out)
        q.snapshot(out/'gpu-before.csv')
        scratch_parent = q.up if disk_scratch else Path('/dev/shm')
        q.check(shutil.disk_usage(scratch_parent).free >= SCRATCH_BUDGET+1024**2, 'scratch insuffisant')
        ram = Path(tempfile.mkdtemp(dir=scratch_parent, prefix='kirari-tfix-combined.'))
        q.dump(out/'scratch.json', {'path': str(ram), 'disk': disk_scratch, 'budget_bytes': SCRATCH_BUDGET})
        env = q.player_environment(ram)
        cache = Path(env['XDG_CACHE_HOME'])/'kirari/engines'
        module = Path(rec['outputs']['kirari_backend_vulkan.so']['path'])
        program = q.stage_binary(ram/'bin', Path(rec['diagnostic_reader']['path']), module)
        for name, info in contract['seed_plans'].items():
            dest = cache / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(info['path'], dest)
        expected = {name: {k: i[k] for k in ('sha256', 'bytes')} for name, i in contract['seed_plans'].items()}
        q.check(q.plans(cache) == expected, 'copie SHA de sept plans')
        for name, info in contract['compilation_cache'].items():
            dest = Path(env['XDG_CACHE_HOME'])/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            q.check(not dest.exists(), 'cache compilation inattendu')
            shutil.copyfile(info['path'], dest)
            q.check(q.sha(dest) == info['sha256'] and dest.stat().st_size == info['bytes'], 'copie cache compilation')
        q.dump(out/'identity.json', {'ram': str(ram), 'plans_before': expected, 'module': q.sha(module),
                                     'reader': q.sha(program), 'compilation_cache_before': contract['compilation_cache'],
                                     'scratch_kind': 'disk' if disk_scratch else 'tmpfs', 'scratch_bytes': scratch_bound(ram)})
        try:
            results = {}
            for label, enabled in (('off', False), ('on', True)):
                folder = ram/f'settings-{label}'
                settings(folder, enabled)
                runenv = {k: v for k, v in env.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD', 'LD_AUDIT')}
                if enabled:
                    runenv['KIRARI_AB_TFIX_VK_PRIVATE'] = '1'
                runenv.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json', VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
                argv = [str(program), 'play', str(q.SOURCE), '--debug', '--mute', '--no-resume', '--present=wayland',
                        '--window=1280x720', '--seconds=6', '--start=220', '--work-height=1080', '--sdr', '--motion=rife',
                        '--no-span-native', '--no-scene-map', '--rife=2',
                        *[flag+str(program.parent/i['relative']) for flag, i in contract['models'].items()],
                        f'--data-dir={folder}', f'--stats={out / label}.tsv']
                q.dump(out/f'{label}.command.json', {'argv': argv, 'private_opt_in': enabled, 'plans_before': q.plans(cache)})
                (out/f'{label}.play.toml').write_text((folder/'play.toml').read_text())
                if disk_scratch:
                    play_disk_bounded(argv, out/f'{label}.log', runenv, ram)
                else:
                    q.player_run(argv, out/f'{label}.log', 90, runenv)
                results[label] = validate(out, label, enabled)
                q.check(q.plans(cache) == expected, 'cache chaud reconstruit/modifié')
                results[label]['plans_unchanged'] = True
                results[label]['scratch_bytes'] = scratch_bound(ram)
                q.dump(out/f'{label}.result.json', results[label])
            q.dump(out/'result.json', {'complete': True, 'results': results, 'scope': GUARDS['scope']})
        finally:
            q.snapshot(out/'gpu-after.csv')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-authorized', action='store_true')
    p.add_argument('--seed-compilation-caches', action='store_true')
    p.add_argument('--disk-scratch', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    rec, contract = preflight(a.seed_compilation_caches)
    if a.disk_scratch:
        q.check(a.seed_compilation_caches, 'cache chaud obligatoire')
        q.check(shutil.disk_usage(q.up).free >= SCRATCH_BUDGET+1024**2, 'disque insuffisant')
        staged = sum(x['bytes'] for group in ('seed_plans','compilation_cache') for x in contract[group].values())
        staged += sum(Path(x['path']).stat().st_size for x in (rec['outputs']['kirari_backend_vulkan.so'],rec['diagnostic_reader']))
        q.check(staged < SCRATCH_BUDGET, 'budget prévol disque')
        contract['disk_scratch'] = {'parent': str(q.up), 'seed_bytes': staged, 'max_bytes_checked': SCRATCH_BUDGET}
    if a.local_authorized:
        gpu(a.out.resolve(), rec, contract, a.disk_scratch)
    else:
        q.dump(a.out.resolve(), contract)
        print('CPU PASS: 7 plans authentifiés, source et trois modèles exacts, TFix demi-1080p, aucun GPU')
