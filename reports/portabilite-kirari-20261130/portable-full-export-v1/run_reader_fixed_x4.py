#!/usr/bin/env python3
"""Comparaison de lecture Wayland SPAN ×2 + RIFE 4.25 ×4 sur le passage 220–226 s."""

import argparse
import csv
import fcntl
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib


import run_reader_motion as motion


REPORT = Path(__file__).resolve().parent

reader = motion.reader
campaign = reader.campaign
p = reader.p
common = reader.common
FACTOR = 4
NVIDIA = 'nvidia'
DRIVER = '620.70.06'
EXPECTED_HZ = 165


def require(condition, message):
    common.check(condition, message)


def source_grid(video):
    probe = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-read_intervals', '218%227',
             '-show_entries', 'stream=width,height,avg_frame_rate,start_time:frame=best_effort_timestamp_time',
             '-of', 'json', video]
    result = json.loads(subprocess.check_output(probe, text=True, timeout=40))
    stream, = result['streams']
    require((stream['width'], stream['height'], stream['avg_frame_rate'], Decimal(stream['start_time']))
            == (1920, 1080, '24000/1001', 0), 'Résolution, PTS origine ou cadence source inattendus')
    pts = [int(Decimal(frame['best_effort_timestamp_time']) * 1_000_000) for frame in result['frames']]
    require(pts and pts[0] < reader.START * 1_000_000 < pts[-1]
            and pts[-1] > (reader.START + reader.DURATION) * 1_000_000
            and all(a < b for a, b in zip(pts, pts[1:])), 'PTS ordinaux source manquants')
    grid = {pts[0]: 0}
    for a, b in zip(pts, pts[1:]):
        for phase in range(1, FACTOR + 1):
            grid[a + ((b - a) * phase + FACTOR // 2) // FACTOR] = phase % FACTOR
    return {'rate': stream['avg_frame_rate'], 'intended_rate': str(FACTOR * Fraction(stream['avg_frame_rate'])),
            'ffprobe': probe, 'pts_us': pts}, grid


def fixed_config(variant, record, folder):
    record, _ = reader.hdr_settings(variant, record, folder)
    settings = Path(record['settings']) / 'play.toml'
    profile = settings.read_text()
    for key, value in {'auto': 'false', 'rife': str(FACTOR), 'factor': '0'}.items():
        profile = reader.setting(profile, 'interpolation', key, value)
    profile = reader.setting(profile, 'stats', 'fps', 'true')
    settings.write_text(profile)
    config = tomllib.loads(profile)
    require(config['interpolation']['auto'] is False and config['interpolation']['rife'] == FACTOR
            and config['interpolation']['factor'] == 0 and config['image']['temporal_fix'] == 'off'
            and config['grade']['enabled'] is True and config['hdr']['output'] == 'on'
            and config['stats']['fps'] is True, 'Profil fixe ×4/HDR/TemporalFix/Show FPS incorrect')
    (folder / 'play-requested.toml').write_text(profile)
    return record, config


def validate_route(log, result, variant, vulkan_route, span_key):
    nvidia = variant == NVIDIA
    movement = nvidia or vulkan_route == 'motion'
    engine = 'tensorrt' if nvidia else 'vulkan'
    require(result['engine'] == engine and result['work_height'] == 1080 and result.get('driver')
            and 'RTX 4070 Ti' in result['gpu'] and result['rife_model'] == 'rife_v4.25.onnx',
            'Moteur, GPU, pilote, modèle RIFE ou résolution inattendus')
    recipe = re.findall(r'RIFE ×4 · rife_v4\.25(?: fused| fusionné)? · HDR · SPAN ×2 · [^\n]*1920x1080 → 3840x2160', log)
    hdr_grade = ('HDR10 output (PQ BT.2020) · HDR · grade', 'sortie HDR10 (PQ BT.2020) · HDR · étalonnage')
    require(recipe and 'RIFE Auto ·' not in log and any(label in log for label in hdr_grade),
            'La recette fixe RIFE ×4 + SPAN ×2 à sortie PQ avec grade est absente')
    forbidden = r'DeviceLost|lecture sans elle|RIFE à la place|repli Vulkan|construit en |artefact réécrit|stabilisation temporelle .*fusionnée|RIFE mouvement (?:refusé|indisponible)|RIFE fusionné indisponible'
    require(not re.search(forbidden, log, re.I), 'Repli, construction ou TemporalFix pendant le passage')
    require('GMFSS union' not in recipe[-1] and 'DistilDRBA' not in recipe[-1], 'Mélange de modèles')
    if nvidia:
        require('sortie flot et masque' in log and 'SPAN FP16 natif chargé' in log,
                'Voie NVIDIA mouvement ou SPAN natif absente')
    elif movement:
        require(f'sortie flot et masque [{motion.TAG}]' in log and span_key in log,
                'Voie Vulkan B2 mouvement ou clé du SPAN qualifié absente')
    else:
        require('sortie image [RIFE_VK_MIXED_DUAL_PRIVATE_V1]' in log, 'Voie Vulkan image optimisée absente')
    counts = re.findall(r'RIFE ×4 : (\d+) paires, (\d+) interpolées, (\d+) coupes de scène, (\d+) dessins tenus', log)
    require(len(counts) == 1 and int(counts[0][1]) > 0, 'Compteur de paires ×4 actif absent')
    if movement:
        passes = re.findall(r'RIFE mouvement : (\d+) passes', log)
        require(len(passes) == 1, 'Compteur de passes mouvement absent ou ambigu')
        rife_passes = int(passes[0])
    else:
        passes = re.findall(r'RIFE : encodage repris sur (\d+) passes, B seule sur (\d+), A et B sur (\d+) après une paire sans passe et (\d+) à froid', log)
        require(len(passes) == 1, 'Compteurs de passes image absents ou ambigus')
        rife_passes = sum(map(int, passes[0]))
    entries = result['gpu_stage']
    stages = {entry['name']: entry for entry in entries}
    require(len(stages) == len(entries) and not any(re.search('tfix|temporalfix', name, re.I) for name in stages),
            'Étapes GPU ambiguës ou TemporalFix actif')
    models = campaign.model_stages(stages, variant, temporalfix=False)
    require(rife_passes > 0 and all(row['count'] > 0 and row['total_ms'] > 0 for row in models.values()),
            'Travail GPU RIFE et SPAN absent')
    return {'recipe': recipe[-1], 'rife_counts': list(map(int, counts[0])), 'rife_passes': rife_passes,
            'rife_timing_delta': models['rife']['count'] - rife_passes, 'models': models}


def pts_evidence(folder, grid, presentation):
    with (folder / 'frames.tsv').open() as stream:
        fresh_pts = [int(row['pts_us']) for row in csv.DictReader(stream, delimiter='\t') if row['fresh'] == '1']
    groups = {'fresh': fresh_pts, 'confirmed': presentation['confirmed_pts']}
    return {name: {'phase_counts': [sum(grid.get(pts) == i for pts in values) for i in range(FACTOR)],
                   'outside_grid': [pts for pts in values if pts not in grid]}
            for name, values in groups.items()}


def requested_window_coverage(grid, presentation):
    start = reader.START * 1_000_000
    duration = reader.DURATION
    end = start + duration * 1_000_000
    expected = {pts: phase for pts, phase in grid.items() if start <= pts < end}
    require(expected, 'Grille PTS vide dans la fenêtre demandée')
    actual = set(presentation['confirmed_pts'])
    confirmed = actual.intersection(expected)
    phases = [{'expected': sum(value == phase for value in expected.values()),
               'confirmed': sum(expected[pts] == phase for pts in confirmed)} for phase in range(FACTOR)]
    return {'start_pts_us': start, 'end_pts_us_excluded': end, 'expected': len(expected),
            'confirmed': len(confirmed), 'missing': len(expected) - len(confirmed),
            'confirmed_per_source_second': len(confirmed) / duration, 'phases': phases}


def prepare_cell(prepared, variant, record, folder, video, vulkan_route):
    record, config = fixed_config(variant, record, folder)
    argv, env = reader.command(prepared, variant, record, folder, video, hdr=True)
    require(argv.count('--rife=2') == 1, 'Option de cadence du témoin inattendue')
    argv[argv.index('--rife=2')] = f'--rife={FACTOR}'
    if variant != NVIDIA and vulkan_route == 'motion':
        argv.remove('--rife-image')
        env.pop('KIRARI_AB_RIFE_VK_GRID_DUAL_PRIVATE')
        env['KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE'] = '1'
    require([option for option in argv if option.startswith('--rife=')] == [f'--rife={FACTOR}']
            and '--motion=rife' in argv and '--no-span-tiles' in argv, 'Options de lecture fixes inattendues')
    return record, config, argv, env


def measure(prepared, variant, source, grid, folder, vulkan_route, motion_data, warmup):
    folder.mkdir()
    row = {'variant': variant, 'warmup': warmup, 'completed': False}
    profile = prepared['variants'][variant]
    cache = Path(profile['cache'])
    try:
        if variant != NVIDIA and vulkan_route == 'motion':
            base, profile_path, cache = motion_data
            profile = {**profile, 'app': base['app'], 'profile': str(profile_path), 'module': base['module'],
                       'module_sha256': base['module_sha256']}
        record, config, argv, env = prepare_cell(prepared, variant, profile, folder, source['argv'][2], vulkan_route)
        before = campaign.inv(variant, cache)
        common.dump(folder / 'command.json', {'argv': argv, 'vulkan_route': vulkan_route, 'app_sha256': p.sha(record['app']),
            'module_sha256': record['module_sha256'], 'module': record['module'], 'config': config,
            'play_settings_sha256': p.sha(folder / 'play-requested.toml'), 'cache': str(cache), 'cache_before': before,
            'environment': {k: v for k, v in env.items() if k.startswith(('KIRARI_AB_', 'VK_'))
                            or k in ('LD_LIBRARY_PATH', 'SDL_VIDEODRIVER', 'XDG_CACHE_HOME')}})
        common.graphics_preflight(folder)
        common.snapshot(folder / 'gpu-before.csv')
        log_path = folder / 'reader.log'
        common.player_run(argv, log_path, 120, env)
        log = log_path.read_text()
        require(tomllib.loads((Path(record['settings']) / 'play.toml').read_text())['stats']['fps'] is True,
                'Show FPS a changé pendant le passage')
        metrics = tomllib.loads((folder / 'reader.toml').read_text())
        presentation = reader.presentation_evidence(str(folder / 'frames'))
        row.update(presentation=presentation, player_metrics=metrics, log_sha256=p.sha(log_path))
        row['cadence'] = pts_evidence(folder, grid, presentation)
        row['requested_window_coverage'] = requested_window_coverage(grid, presentation)
        row['settings_evidence'] = validate_route(log, metrics, variant, vulkan_route,
            motion_data[0]['expected_new_span_key'] if motion_data else None)
        row['grade'] = reader.grade_evidence(log)
        row['cache_evidence'] = campaign.cache_evidence(variant, before, campaign.inv(variant, cache))
        validation = reader.presentation_validation(presentation, metrics)
        row['presentation_validation'] = validation
        require(not validation and abs(presentation['screen_hz'] - EXPECTED_HZ) < 0.5,
                'Validation Wayland/cadence écran : ' + ', '.join(validation))
        require(row['grade']['hdr10'] and row['grade']['gpu_approx_sum_ms'] > 0
                and bool(row['grade']['source']) == (variant == NVIDIA or vulkan_route == 'motion'),
                'Grade mesuré ou placement inattendu')
        require(row['settings_evidence']['rife_timing_delta'] == 0, 'Horodatages GPU RIFE incomplets')
        for sample in row['cadence'].values():
            phases = sample['phase_counts']
            require(not sample['outside_grid'] and phases[1] + phases[3] > 0,
                    'Grille PTS ×4 invalide ou quarts non observés')
        row['completed'] = True
    except Exception as exc:
        row['reason'] = str(exc)
    finally:
        if (folder / 'gpu-before.csv').exists():
            try:
                common.snapshot(folder / 'gpu-after.csv')
            except Exception as exc:
                row.update(completed=False, gpu_after_reason=str(exc))
        common.dump(folder / 'result.json', row)
    print(json.dumps({'label': folder.name, 'completed': row['completed'], 'reason': row.get('reason'),
                      'visible_fps': row.get('presentation', {}).get('visible_fps')}, ensure_ascii=False), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-authorized', action='store_true')
    parser.add_argument('--vulkan-route', choices=('motion', 'image'), default='motion')
    parser.add_argument('--only', choices=('nvidia', 'vulkan'))
    parser.add_argument('--output', type=Path, default=REPORT / 'reader-gpu-hdr-fixed-x4-v1')
    args = parser.parse_args()
    selected = (NVIDIA, 'dual_conf') if args.only is None else (NVIDIA,) if args.only == 'nvidia' else ('dual_conf',)
    prepared = campaign.preflight(export=False, selection=selected, check_play=False)
    source = motion.load(reader.NVIDIA_REFERENCE)
    require(p.sha(source['argv'][2]) == source['source_sha256'], 'Source du comparatif différente')
    source_evidence, grid = source_grid(source['argv'][2])
    nvidia = prepared['variants'][NVIDIA]
    if NVIDIA in selected:
        drain = motion.load(reader.DRAIN_RECEIPT)
        require(drain['parent_app_sha256'] == nvidia['app_sha256'] and p.sha(drain['app']) == drain['app_sha256']
                and Path(drain['app']).parent == Path(nvidia['app']).parent, 'Lecteur NVIDIA de mesure différent')
        nvidia['app'] = drain['app']
    use_motion = args.vulkan_route == 'motion' and 'dual_conf' in selected
    if use_motion:
        _, _, base, cfg = motion.preflight()
    with tempfile.TemporaryDirectory(prefix='kirari-rife-x4-preflight-', dir='/tmp') as tmp:
        for variant in selected:
            folder = Path(tmp) / variant
            folder.mkdir()
            record = {**prepared['variants'][variant], 'profile': str(folder)}
            if use_motion and variant != NVIDIA:
                record['app'] = base['app']
            _, _, argv, _ = prepare_cell(prepared, variant, record, folder, source['argv'][2], args.vulkan_route)
            for option, model in (('--model=', 'span'), ('--rife-model=', 'rife')):
                weights, = [word.removeprefix(option) for word in argv if word.startswith(option)]
                require(p.sha(weights) == prepared[model]['sha256'], f'Poids de la commande {variant} : {model}')
    print(f'Prévol CPU réussi · 24000/1001 ×4 = {source_evidence["intended_rate"]} i/s · {args.vulkan_route} · Show FPS actif', flush=True)
    if not args.local_authorized:
        return 0
    out = args.output.resolve()
    profile = p.DEST / out.name
    require(not out.exists() and (not use_motion or not profile.exists()), 'Répertoire de mesure déjà utilisé')
    sequence = [(f'chauffe-{v}', v, True) for v in selected]
    order = (*selected, *reversed(selected)) if args.only is None else selected
    sequence.extend((f'{i}-{v}', v, False) for i, v in enumerate(order, 1))
    locks = (Path('/run/user/1000/kirari-banc-zml-1000.lock'), p.ROOT / 'build/chantier-nvidia/rtx.lock')
    with locks[0].open('rb') as primary, locks[1].open('rb') as secondary:
        for lock in (primary, secondary):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir()
        common.dump(out / 'source-pts.json', {**source_evidence, 'sha256': source['source_sha256']})
        motion_data = (base, profile, motion.make_profile(cfg, profile)) if use_motion else None
        rows = [measure(prepared, v, source, grid, out / label, args.vulkan_route, motion_data, warm)
                for label, v, warm in sequence]
        windows = {v: [(item['presentation']['first_pts_us'], item['presentation']['last_pts_us'])
                       for item in rows if item['variant'] == v and not item['warmup'] and 'presentation' in item]
                   for v in selected}
        edges = [edge for variant in windows.values() for edge in variant]
        same_window = len(edges) == len(order) and all(max(values) - min(values) <= 42_000 for values in zip(*edges))
        complete = all(row['completed'] for row in rows) and same_window
        common.dump(out / 'summary.json', {'completed': complete, 'rows': rows, 'order': sequence, 'source': source_evidence,
            'source_sha256': source['source_sha256'], 'factor': FACTOR, 'auto': False, 'show_fps': True, 'vulkan_route': args.vulkan_route,
            'driver': DRIVER, 'screen_hz': EXPECTED_HZ, 'windows': windows, 'same_window': same_window,
            'start_seconds': reader.START, 'duration_seconds': reader.DURATION, 'hdr_grade': True, 'temporalfix': False,
            'warm': 'Processus frais par passage, caches moteurs chauds, une chauffe par backend avant ABBA.'})
    return 0 if complete else 3


if __name__ == '__main__':
    raise SystemExit(main())
