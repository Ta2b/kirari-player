#!/usr/bin/env python3
"""Measure the six warm full chains in Kirari during the same Wayland passage."""

import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tomllib

import run as campaign

p = campaign.p
common = campaign.common
OUT = p.HERE / 'reader-gpu-v1'
HDR_OUT = p.HERE / 'reader-gpu-hdr-v1'
HDR_AUTO_OUT = p.HERE / 'reader-gpu-hdr-auto-v1'
NVIDIA_REFERENCE = p.ROOT / 'reports/nvidia-stack-upgrade-20261130/full-chain-common-nvidia-preflight-v2.json'
DRAIN_RECEIPT = p.HERE / 'reader-drain-prepare.json'
START = 220
DURATION = 6
sys.path.insert(0, str(p.ROOT / 'tools/bench'))
from nvidia_ablation_e2e import presentation_evidence


def command(prepared, variant, record, folder, video, *, hdr=False, auto_instant=False):
    argv, env = campaign.command(prepared, variant, record, folder, folder / 'unused.mkv')
    argv[2] = video
    replacements = {
        '--seconds=': f'--seconds={DURATION}',
        '--present=': '--present=wayland',
        '--stats=': f'--stats={folder / "frames.tsv"}',
    }
    for prefix, replacement in replacements.items():
        indexes = [i for i, word in enumerate(argv) if word.startswith(prefix)]
        common.check(len(indexes) == 1, 'Une option attendue ' + prefix)
        argv[indexes[0]] = replacement
    argv = [arg for arg in argv if not arg.startswith('--keys=')]
    argv += [f'--start={START}', '--no-shot-cuts', f'--bench-out={folder / "reader.toml"}']
    if hdr:
        argv.remove('--sdr')
        argv.append('--no-span-tiles')
        env.pop('KIRARI_AB_TFIX_VK_PRIVATE', None)
    if auto_instant:
        argv.remove('--rife=2')  # Un multiplicateur CLI coupe le mode Auto.
    return argv, env


def check_route(log, result, variant, *, hdr=False, auto_instant=False):
    expected = 'tensorrt' if variant == 'nvidia' else 'vulkan'
    common.check(result['engine'] == expected and result['work_height'] == 1080, 'Moteur ou résolution inattendue')
    if not hdr:
        common.check('stabilisation temporelle light fusionnée' in log and 'réseau à demi-taille' in log,
                     'TemporalFix Light absent')
    motion = 'RIFE Auto' if auto_instant else 'RIFE ×2'
    common.check('SPAN ×2' in log and motion in log and '1920x1080 → 3840x2160' in log,
                 'Chaîne vidéo demandée absente')
    if auto_instant:
        common.check(re.search(r'(?:Rapide · \d+ i/s planifiées|Fast · \d+ planned fps)', log),
                     'Mode Instantané non observé pendant la lecture')
    if variant in ('dual_conf', *campaign.pools.NAMES):
        common.check('sortie image [RIFE_VK_MIXED_DUAL_PRIVATE_V1]' in log, 'RIFE dual absent')
    if variant == 'sycl':
        common.check('banc pool SYCL : shaderInt64 actif sur le VkDevice adopté' in log, 'Int64 absent')
    refused = r'DeviceLost|lecture sans elle|RIFE à la place|repli Vulkan|construit en |artefact réécrit'
    if not hdr:
        refused += r'|profil GPU · grade HDR'
    common.check(not re.search(refused, log, re.I), 'Repli ou construction pendant le lecteur')


def stage_evidence(log, metrics, variant, *, hdr=False, auto_instant=False, span=True, rife=True):
    entries = metrics['gpu_stage']
    stages = {item['name']: item for item in entries}
    common.check(len(stages) == len(entries), 'Étapes GPU dupliquées')
    models = campaign.model_stages(stages, variant, temporalfix=not hdr, span=span, rife=rife)
    counts = {name: data['count'] for name, data in models.items()}
    for role, data in models.items():
        common.check(isinstance(counts[role], int) and counts[role] > 0 and
                     all(math.isfinite(data[key]) and data[key] > 0 for key in ('total_ms', 'median_ms', 'p95_ms')),
                     'Horodatage GPU invalide ' + role)
    temporal = re.findall(r'stabilisation temporelle : (\d+) passes, (\d+) reflétées à un bord, (\d+) ingestions brutes encodées une fois', log)
    mode = 'Auto' if auto_instant else '×2'
    motion = re.findall(rf'RIFE {mode} : (\d+) paires, (\d+) interpolées, (\d+) coupes de scène, (\d+) dessins tenus', log)
    work = {}
    rife_counts = []
    if rife:
        common.check(len(motion) == 1, 'Compteurs RIFE absents ou ambigus')
        rife_counts = list(map(int, motion[0]))
        motion_passes = re.findall(r'RIFE mouvement : (\d+) passes', log) if auto_instant else []
        common.check(len(motion_passes) <= 1, 'Compteur de passes RIFE ambigu')
        actual_passes = int(motion_passes[0]) if motion_passes else rife_counts[1]
        if auto_instant and not motion_passes:
            # Les paires sont comptées à leur planification. Les quatre modalités d'encodage
            # comptent chaque passe RIFE image effectivement lancée.
            encodes = re.findall(r'RIFE : encodage repris sur (\d+) passes, B seule sur (\d+), A et B sur (\d+) après une paire sans passe et (\d+) à froid', log)
            common.check(len(encodes) == 1, 'Compteur d’encodage RIFE image absent ou ambigu')
            actual_passes = sum(map(int, encodes[0]))
        work['rife'] = actual_passes
    else:
        common.check(not any('moteur RIFE' in name for name in stages), 'RIFE actif dans le témoin SPAN seul')
    if not span:
        common.check(not any(name == 'moteur 3×1080×1920' or name.startswith('moteur SPAN') for name in stages),
                     'SPAN actif dans le témoin RIFE seul')
    if hdr:
        common.check(not temporal and not re.search(r'stabilisation temporelle .*fusionnée', log)
                     and not any(re.search(r'temporalfix|tfix', name, re.I) for name in stages),
                     'TemporalFix actif dans le passage HDR')
        tfix_counts = []
    else:
        common.check(len(temporal) == 1, 'Compteurs TemporalFix absents ou ambigus')
        passes, reflected, encodes = map(int, temporal[0])
        work.update(tfix_encode=encodes, tfix_window=passes)
        tfix_counts = [passes, reflected, encodes]
    timing_count_delta = {name: counts[name] - expected for name, expected in work.items()}
    return {'model_gpu_stages': models, 'model_counts': counts,
            'model_gpu_sum_ms': sum(data['total_ms'] for data in models.values()),
            'gpu_timing_complete': all(delta == 0 for delta in timing_count_delta.values()),
            'timing_count_delta': timing_count_delta,
            'tfix_counts': tfix_counts, 'rife_counts': rife_counts, 'rife_profile_counter': work.get('rife', 0)}


def grade_evidence(log):
    source = re.findall(r'grade avant le warp : (\d+) images sources gradées, moyenne GPU (\d+\.\d+) ms', log)
    screen = re.findall(r'profil GPU · grade HDR · (.*?) : moyenne (\d+\.\d+) ms \((\d+) passes\)', log)
    sources = [{'frames': int(n), 'mean_gpu_ms': float(ms)} for n, ms in source if int(n) > 0]
    passes = [{'name': name, 'mean_gpu_ms': float(ms), 'count': int(n)} for name, ms, n in screen if int(n) > 0]
    hdr_max = [int(n) for n in re.findall(r'--hdr-metadata : maximum annoncé (\d+) nits', log) if int(n) > 0]
    # placebo_grade.cpp emits a positive announcement only on an actual PQ target.
    hdr10 = bool(hdr_max)
    total = sum(row['frames'] * row['mean_gpu_ms'] for row in sources)
    total += sum(row['count'] * row['mean_gpu_ms'] for row in passes)
    return {'hdr10': hdr10, 'announced_max_nits': hdr_max, 'source': sources, 'screen_passes': passes,
            'gpu_approx_sum_ms': total}


def setting(text, table, key, value):
    section = re.search(rf'^\[{table}\]\n(.*?)(?=^\[|\Z)', text, re.M | re.S)
    if section is None:
        return text.rstrip() + f'\n\n[{table}]\n{key} = {value}\n'
    payload, count = re.subn(rf'^{key} = .*$', f'{key} = {value}', section[1], flags=re.M)
    common.check(count <= 1, f'Réglage ambigu {table}.{key}')
    if count == 0:
        payload = f'{key} = {value}\n' + payload
    return text[:section.start(1)] + payload + text[section.end(1):]


def hdr_settings(variant, record, out, *, auto_instant=False):
    original = Path(record['settings'])
    if variant == 'nvidia':
        baseline = (original / 'play.toml').read_text()
    else:
        seed = (p.OLD / 'mixed-on.play.toml').read_text()
        install = next(line for line in seed.splitlines() if line.startswith('install_dir = '))
        baseline = p.r(seed, install, f'install_dir = "{original / "moteurs"}"')
    common.check(hashlib.sha256(baseline.encode()).hexdigest() == record['settings_sha256'],
                 'Empreinte du profil de référence ' + variant)
    config = out / 'settings'
    config.mkdir()
    profile = setting(baseline, 'image', 'temporal_fix', '"off"')
    profile = setting(profile, 'grade', 'enabled', 'true')
    profile = setting(profile, 'hdr', 'output', '"on"')
    profile = setting(profile, 'engines', 'install_dir', json.dumps(str(config / 'moteurs')))
    profile = setting(profile, 'stats', 'fps', 'true')
    expected = tomllib.loads(baseline)
    expected['image']['temporal_fix'] = 'off'
    expected['grade']['enabled'] = True
    expected.setdefault('hdr', {})['output'] = 'on'
    expected['engines']['install_dir'] = str(config / 'moteurs')
    expected.setdefault('stats', {})['fps'] = True
    if auto_instant:
        # Valeurs imposées par le menu Mode → Instantané : limite interne kAutoMaxStep, plafond écran Auto.
        auto_fields = {'auto': True, 'auto_mode': 'libre', 'auto_cap': 0, 'rife': 10}
        for key, value in auto_fields.items():
            profile = setting(profile, 'interpolation', key, json.dumps(value))
        expected['interpolation'].update(auto_fields)
    common.check(tomllib.loads(profile) == expected, 'Réglages HDR du profil différents')
    (config / 'play.toml').write_text(profile)
    (config / 'settings.toml').write_bytes((original / 'settings.toml').read_bytes())
    return {**record, 'settings': str(config)}, p.sha(config / 'play.toml')


def fps_settings(record, out):
    original = Path(record['settings'])
    baseline = (original / 'play.toml').read_text()
    common.check(hashlib.sha256(baseline.encode()).hexdigest() == record['settings_sha256'],
                 'Empreinte du profil de référence')
    config = out / 'settings'
    config.mkdir()
    profile = setting(baseline, 'stats', 'fps', 'true')
    expected = tomllib.loads(baseline)
    expected.setdefault('stats', {})['fps'] = True
    common.check(tomllib.loads(profile) == expected, 'Réglage FPS du profil différent')
    (config / 'play.toml').write_text(profile)
    (config / 'settings.toml').write_bytes((original / 'settings.toml').read_bytes())
    return {**record, 'settings': str(config)}, p.sha(config / 'play.toml')


def presentation_validation(presentation, metrics):
    errors = list(presentation['validation'])
    if abs(presentation['first_pts_us'] - START * 1_000_000) > 100_000 or abs(
            presentation['media_span_us'] - DURATION * 1_000_000) > 250_000:
        errors.append('Fenêtre média réellement jouée différente de la demande')
    if abs(metrics.get('new_frames', -999) - presentation['fresh']) > 2:
        errors.append('Le compteur TOML d’images neuves diverge du relevé de présentation')
    if not presentation['screen_hz']:
        errors.append('Fréquence physique absente des retours écran')
    return errors


def measure(prepared, variant, video, out, *, hdr=False, auto_instant=False):
    record = prepared['variants'][variant]
    folder = out / variant
    folder.mkdir()
    if hdr:
        record, config_sha = hdr_settings(variant, record, folder, auto_instant=auto_instant)
    else:
        record, config_sha = fps_settings(record, folder)
    argv, env = command(prepared, variant, record, folder, video, hdr=hdr, auto_instant=auto_instant)
    common.dump(folder / 'command.json', {'argv': argv, 'library_path': env['LD_LIBRARY_PATH'],
                                         'play_settings_sha256': config_sha})
    before_cache = campaign.inv(variant, Path(record['cache']))
    campaign.cache_evidence(variant, record['cache_initial'], before_cache)
    common.graphics_preflight(folder)
    common.snapshot(folder / 'gpu-before.csv')
    row = {'variant': variant, 'completed': False}
    try:
        log_path = folder / 'reader.log'
        common.player_run(argv, log_path, 120, env)
        log = log_path.read_text()
        with (folder / 'reader.toml').open('rb') as f:
            metrics = tomllib.load(f)
        check_route(log, metrics, variant, hdr=hdr, auto_instant=auto_instant)
        presentation = presentation_evidence(str(folder / 'frames'))
        row.update(presentation=presentation, player_metrics=metrics, log_sha256=p.sha(log_path))
        row.update(stage_evidence(log, metrics, variant, hdr=hdr, auto_instant=auto_instant))
        if hdr:
            row['grade'] = grade_evidence(log)
            common.check(row['grade']['hdr10'] and row['grade']['gpu_approx_sum_ms'] > 0,
                         'Sortie HDR10 ou exécution du grade absente')
        row['cache_evidence'] = campaign.cache_evidence(
            variant, before_cache, campaign.inv(variant, Path(record['cache'])))
        row['presentation_validation'] = presentation_validation(presentation, metrics)
        common.check(not row['presentation_validation'], '; '.join(row['presentation_validation']))
        common.check(row['gpu_timing_complete'], 'Horodatages GPU incomplets pour le travail exécuté')
        row['completed'] = True
    except Exception as exc:
        row['reason'] = str(exc)
    finally:
        common.snapshot(folder / 'gpu-after.csv')
        common.dump(folder / 'result.json', row)
    print(json.dumps({key: row.get(key) for key in ('variant', 'completed', 'reason', 'model_counts', 'model_gpu_sum_ms')}), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-authorized', action='store_true')
    parser.add_argument('--variant', choices=campaign.SCHEDULE)
    parser.add_argument('--drain', action='store_true')
    parser.add_argument('--hdr-grade', action='store_true')
    parser.add_argument('--rife-auto-instant', action='store_true')
    args = parser.parse_args()
    if args.drain and args.variant != 'nvidia':
        parser.error('--drain demande --variant nvidia')
    if args.rife_auto_instant and not args.hdr_grade:
        parser.error('--rife-auto-instant demande --hdr-grade')
    schedule = (args.variant,) if args.variant else campaign.SCHEDULE
    out = OUT.with_name(f'{OUT.name}-{args.variant}-repeat') if args.variant else OUT
    if args.hdr_grade:
        base = HDR_AUTO_OUT if args.rife_auto_instant else HDR_OUT
        out = base.with_name(f'{base.name}-{args.variant}') if args.variant else base
    prepared = campaign.preflight(export=False, selection=schedule, check_play=not args.hdr_grade)
    if args.drain or (args.hdr_grade and 'nvidia' in schedule):
        if args.drain:
            out = out.with_name(f'{out.name}-drain') if args.hdr_grade else OUT.with_name(f'{OUT.name}-nvidia-drain')
        drain = json.loads(DRAIN_RECEIPT.read_text())
        nvidia = prepared['variants']['nvidia']
        common.check(drain['parent_app_sha256'] == nvidia['app_sha256']
                     and p.sha(drain['app']) == drain['app_sha256']
                     and Path(drain['app']).parent == Path(nvidia['app']).parent, 'Lecteur de mesure différent')
        nvidia['app'] = drain['app']
    source = json.loads(NVIDIA_REFERENCE.read_text())
    video = source['argv'][2]
    common.check(p.sha(video) == source['source_sha256'], 'Source vidéo différente')
    if not args.local_authorized:
        print('CPU reader preflight PASS', len(schedule), 'variants, same 220–226s window')
        return 0
    common.check(not out.exists(), 'Lecture déjà tentée')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as primary, (p.ROOT / 'build/chantier-nvidia/rtx.lock').open('rb') as secondary:
        for lock in (primary, secondary):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir()
        rows = [measure(prepared, variant, video, out, hdr=args.hdr_grade,
                        auto_instant=args.rife_auto_instant) for variant in schedule]
        good = all(row['completed'] for row in rows)
        common.dump(out / 'summary.json', {'completed': good, 'rows': rows,
                    'source_sha256': source['source_sha256'], 'start_seconds': START, 'duration_seconds': DURATION,
                    'hdr_grade': args.hdr_grade, 'temporalfix': not args.hdr_grade,
                    'rife_auto_instant': args.rife_auto_instant,
                    'scope': 'Lecture Wayland. Les totaux GPU décrivent le travail réellement exécuté et doivent être accompagnés de leurs compteurs.'})
        return 0 if good else 3


if __name__ == '__main__':
    sys.exit(main())
