"""Read the same HDR Auto scene using the qualified private Vulkan motion prototype."""

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import tomllib

import run_reader as reader


p = reader.p
common = reader.common
OUT = p.HERE / 'reader-gpu-hdr-auto-vulkan-motion'
PROFILE = p.DEST / 'hdr-auto-vulkan-motion'
GRADE_BUILD = p.HERE / 'motion-grade-placement-prepare.json'
PREVIOUS = p.REPORT / 'rife-fused-diagnostic/wide-private/motion-b2-private/span-private'
SPAN = PREVIOUS / 'retune4x8-private'
TAG = 'RIFE_VK_MIXED_MOTION_B2_PRIVATE_V1'


def load(path):
    return json.loads(path.read_text())


def preflight():
    prepared = reader.campaign.preflight(export=False, selection=('stock',), check_play=False)
    source = load(reader.NVIDIA_REFERENCE)
    video = source['argv'][2]
    common.check(p.sha(video) == source['source_sha256'], 'Source du comparatif différente')
    base = load(PREVIOUS / 'prepare-v1.json')
    quality = load(SPAN / 'quality/result.json')
    common.check(quality['completed'] and quality['byte_exact_to_independently_qualified_local']
                 and quality['combined_rgb_gate55'] and quality['ring_exact'], 'Qualification motion et SPAN absente')
    cfg = load(SPAN / 'prepare-v1.json')['profiles']['candidate']
    common.check(p.sha(base['app']) == base['app_sha256'] and p.sha(base['module']) == base['module_sha256'],
                 'Identité du lecteur motion')
    common.check(p.sha(base['source_span']) == prepared['span']['sha256']
                 and p.sha(base['model']['file']) == prepared['rife']['sha256'], 'Poids différents')
    common.check(p.inventory(Path(cfg['cache'])) == cfg['cache_initial'], 'Cache warm qualifié différent')
    return prepared, source, base, cfg


def make_profile(cfg, profile):
    old_cache = Path(cfg['cache'])
    old_models = Path(cfg['models'])
    cache = profile / 'profil/.cache/kirari/engines/vulkan'
    models = profile / 'profil/.cache/kirari/modeles'
    cache.mkdir(parents=True)
    models.mkdir(parents=True)
    for key in cfg['cache_initial']:
        p.copy_reflink(old_cache / key, cache / key)
    for model in old_models.iterdir():
        if model.is_file():
            p.copy_reflink(model, models / model.name)
    return cache


def run_cell(prepared, source, base, profile, cache, out, *, placement=None, ablation=None):
    record, config_sha = reader.hdr_settings('stock', prepared['variants']['stock'], out, auto_instant=True)
    record.update(profile=str(profile), app=base['app'])
    cache_before = p.inventory(cache)
    argv, env = reader.command(prepared, 'dual_conf', record, out, source['argv'][2], hdr=True, auto_instant=True)
    argv.remove('--rife-image')
    env.pop('KIRARI_AB_RIFE_VK_GRID_DUAL_PRIVATE')
    env['KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE'] = '1'
    if placement == 'screen':
        env['KIRARI_AB_GRADE_FINAL_ONLY'] = '1'
    span = ablation != 'rife-only'
    rife = ablation != 'span-only'
    if not span:
        argv.append('--no-upscale')
    if not rife:
        argv.append('--rife=0')
    common.dump(out / 'command.json', {'argv': argv, 'play_settings_sha256': config_sha,
                                       'module_sha256': base['module_sha256'], 'cache_before': cache_before,
                                       'grade_placement': placement, 'ablation': ablation})
    common.graphics_preflight(out)
    common.snapshot(out / 'gpu-before.csv')
    row = {'variant': 'vulkan-motion', 'placement': placement, 'ablation': ablation, 'completed': False}
    try:
        log_path = out / 'reader.log'
        common.player_run(argv, log_path, 120, env)
        log = log_path.read_text()
        metrics = tomllib.loads((out / 'reader.toml').read_text())
        presentation = reader.presentation_evidence(str(out / 'frames'))
        row.update(presentation=presentation, player_metrics=metrics, log_sha256=p.sha(log_path))
        if span and rife:
            reader.check_route(log, metrics, 'vulkan-motion', hdr=True, auto_instant=True)
        else:
            common.check(metrics['engine'] == 'vulkan' and metrics['work_height'] == 1080
                         and 'construit en ' not in log and 'artefact réécrit' not in log,
                         'Moteur, résolution ou cache du témoin inattendus')
        if span:
            common.check(base['expected_new_span_key'] in log, 'Plan SPAN inattendu')
        if rife:
            common.check(f'sortie flot et masque [{TAG}]' in log and 'RIFE mouvement : estimé' in log
                         and ('Fast ·' in log or 'Rapide ·' in log), 'Chemin RIFE mouvement Auto inattendu')
        row.update(reader.stage_evidence(log, metrics, 'vulkan-motion', hdr=True, auto_instant=True,
                                         span=span, rife=rife))
        row['grade'] = reader.grade_evidence(log)
        row['presentation_validation'] = reader.presentation_validation(presentation, metrics)
        common.check(row['grade']['hdr10'] and row['grade']['gpu_approx_sum_ms'] > 0, 'Grade HDR absent')
        if placement is not None:
            screen = placement == 'screen'
            common.check(('banc grade : écran final' in log) == screen and bool(row['grade']['source']) != screen
                         and (not screen or bool(row['grade']['screen_passes'])), 'Placement du grade différent')
        common.check(not row['presentation_validation'], '\n'.join(row['presentation_validation']))
        row['cache_evidence'] = reader.campaign.cache_evidence('vulkan-motion', cache_before, p.inventory(cache))
        common.check(row['gpu_timing_complete'], 'Compteurs GPU incomplets')
        row['completed'] = True
    except Exception as exc:
        row['reason'] = str(exc)
    finally:
        common.snapshot(out / 'gpu-after.csv')
        common.dump(out / 'result.json', row)
    print(json.dumps({key: row.get(key) for key in ('placement', 'ablation', 'completed', 'reason',
                                                   'model_counts', 'model_gpu_sum_ms')}), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-authorized', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--grade-placement-abba', action='store_true')
    mode.add_argument('--model-ablation', action='store_true')
    args = parser.parse_args()
    prepared, source, base, cfg = preflight()
    out, profile = OUT, PROFILE
    schedule = [(None, None, None)]
    if args.grade_placement_abba or args.model_ablation:
        grade_build = load(GRADE_BUILD)
        common.check(grade_build['parent_app_sha256'] == base['app_sha256']
                     and grade_build['flag'] == 'KIRARI_AB_GRADE_FINAL_ONLY'
                     and p.sha(grade_build['app']) == grade_build['app_sha256'], 'Binaire du banc de placement')
        base['app'] = grade_build['app']
        if args.grade_placement_abba:
            suffix = '-grade-abba'
            schedule = [('a1', 'source', None), ('b1', 'screen', None), ('b2', 'screen', None), ('a2', 'source', None)]
        else:
            suffix = '-model-ablation'
            schedule = [('both1', 'screen', None), ('span-only', 'screen', 'span-only'),
                        ('rife-only', 'screen', 'rife-only'), ('both2', 'screen', None)]
        out = OUT.with_name(OUT.name + suffix)
        profile = PROFILE.with_name(PROFILE.name + suffix)
    if not args.local_authorized:
        print('Prévol CPU du lecteur Vulkan mouvement et de son cache chaud réussi.')
        return 0
    common.check(not out.exists() and not profile.exists() and shutil.disk_usage(profile.parent).free > 1536 * 1024**2,
                 'Répertoire neuf et espace disponible')
    locks = (Path('/run/user/1000/kirari-banc-zml-1000.lock'), p.ROOT / 'build/chantier-nvidia/rtx.lock')
    with locks[0].open('rb') as primary, locks[1].open('rb') as secondary:
        for lock in (primary, secondary):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir()
        cache = make_profile(cfg, profile)
        rows = []
        for label, placement, ablation in schedule:
            cell = out / label if label else out
            cell.mkdir(exist_ok=True)
            rows.append(run_cell(prepared, source, base, profile, cache, cell, placement=placement,
                                 ablation=ablation))
        complete = all(row['completed'] for row in rows)
        if args.grade_placement_abba or args.model_ablation:
            common.dump(out / 'summary.json', {'completed': complete, 'rows': rows,
                                               'source_sha256': source['source_sha256'], 'order': schedule})
    return 0 if complete else 3


if __name__ == '__main__':
    raise SystemExit(main())
