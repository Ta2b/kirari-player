#!/usr/bin/env python3
"""Diagnostic source réelle / guide seul, sans changer la recette RIFE ×2 préwarp.

Ne pas lancer sans verrou GPU. Repart exactement du banc intégré archivé ;
la variante guide seul coupe les deux consommateurs calques/plaque dans le TOML
mais conserve NVOF et le guide. Aucune porte du banc précédent n'est relâchée.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tomllib

from lumieres_gpu import capture_records, compare, player_environment, run, source_pts
from lumieres_interp_gpu import classify_synthetic, motion_gate


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def derive(command, settings, out, tag, count, sources):
    command = [x for x in command if not x.startswith(('--data-dir=', '--snapshot=', '--snapshot-frames='))]
    if sources:
        command.remove('--snapshot-interpolated')
    required = {'--rife=2', '--motion=rife', '--scene-map', '--snapshot-video-only', '--trt-cache-only'}
    if not required <= set(command) or ('--effect-highlights' in command) != (tag in ('guided', 'control')):
        raise ValueError('référence hors recette RIFE ×2 préwarp')
    return [*command, f'--data-dir={settings}', f'--snapshot={out / (tag + ".pq.ppm")}', f'--snapshot-frames={count}']


def configure(reference, settings, tag, guide_only):
    original = reference / f'reglages-{tag}'
    settings.mkdir()
    shutil.copy2(original/'settings.toml', settings/'settings.toml')
    text = (original/'play.toml').read_text()
    text = re.sub(r'(?m)^install_dir\s*=.*$', 'install_dir = '+json.dumps(str(settings/'moteurs')), text)
    if guide_only:
        if re.search(r'(?m)^\s*(?:layers|background_plate)\s*=', text):
            text = re.sub(r'(?m)^\s*(?:layers|background_plate)\s*=.*\n', '', text)
        text = text.replace('[interpolation]\n', '[interpolation]\nlayers = false\nbackground_plate = false\n')
    path = settings/'play.toml'
    path.write_text(text)
    verify_settings(path, guide_only)


def verify_settings(path, guide_only):
    values = tomllib.loads(path.read_text())
    if values['interpolation']['span_order'] != 'after' or not values['grade']['enabled'] or not values['image']['upscale']:
        raise ValueError('grade/ordre/SPAN de référence modifié')
    if guide_only and (values['interpolation'].get('layers') is not False or values['interpolation'].get('background_plate') is not False):
        raise ValueError('désactivation locale calques/plaque non attestée')


GRADE_SCREEN_MARKER = 'grade diagnostic : écran final (grade source avant le warp non installé)'


def validate_log(log, guide_only, grade_at_screen=False):
    if not all(x in log for x in ('instantané vidéo seule : sans interface ni incrustations',
            'HDR10 output (PQ BT.2020) · HDR · grade', 'SPAN FP16 natif chargé', 'RIFE ×2 :')):
        raise ValueError('recette HDR RIFE SPAN ×2 non attestée')
    graded_sources = bool(re.search(r'grade avant le warp : [1-9]\d* images sources gradées', log))
    if grade_at_screen:
        if GRADE_SCREEN_MARKER not in log or graded_sources:
            raise ValueError('grade écran seul non attesté (ou sources encore gradées)')
    elif not graded_sources or GRADE_SCREEN_MARKER in log:
        raise ValueError('grade réellement effectué avant warp non attesté')
    if not re.search(r'carte de la scène : [1-9]\d* paires lancées', log):
        raise ValueError('carte NVOF réellement active non attestée')
    layer = re.search(r'calques : (\d+) paires avec calques[^\n]*?; plaque : (\d+) clés, (\d+) sources reprises', log)
    activation = 'plaque de décor : la sortie de SPAN d\'une image clé par plan' in log
    gpu_layers = bool(re.search(r'profil GPU [·:] (?:calques|plaque de décor)\s*[·:]', log))
    if guide_only and (layer or activation or gpu_layers):
        raise ValueError('calques/plaque active malgré les deux réglages faux')
    if not guide_only and not (layer and int(layer[1]) > 0 and int(layer[2]) > 0 and activation):
        raise ValueError('chaîne intégrée calques/plaque non attestée')
    return {'scene_on': True, 'grade_route': 'screen' if grade_at_screen else 'prewarp',
            'layers_requested': not guide_only, 'layer_summary': list(layer.groups()) if layer else None,
            'plate_activation': activation, 'gpu_layer_stages': gpu_layers,
            'note': 'Le code ne journalise pas positivement les deux options off ; preuve par TOML exact et absence de toute activation/mesure.'}


def source_records(records, pts, amplitudes, directory):
    found = {}
    positions = {p: i for i, p in enumerate(pts)}
    for row in records:
        if (row['t_num'], row['t_den']) != (0, 1) or row['left'] != row['right']:
            continue
        pos = row['pts_us']
        if pos not in positions:
            raise ValueError(f'PTS de source non exact : {row}')
        at = positions[pos]
        if pos in found:
            if digest(directory/found[pos]['file']) != digest(directory/row['file']):
                raise ValueError(f'capture répétée à PTS {pos} non identique')
            if found[pos]['sure_percent_rounded'] != row['sure_percent_rounded']:
                raise ValueError(f'masque de source répété incohérent à PTS {pos}')
            continue
        found[pos] = {**row, 'source_index': at, 'amplitude': amplitudes[at]}
    return found


def source_pairs(base, guided, directory, fixture):
    rows = []
    for pos in sorted(base.keys() & guided.keys()):
        a, b = base[pos], guided[pos]
        if a['source_index'] != b['source_index'] or a['left'] != b['left']:
            raise ValueError(f'identité source différente à PTS {pos}')
        rows.append({**b, 'base_file': a['file'], **compare(directory/a['file'], directory/b['file'], b['source_index'], fixture)})
    post = [r for r in rows if r['source_index'] >= 29 and r['amplitude'] == 0]
    gate = {'positive_mask': any(r['amplitude'] > 0 and (r['sure_percent_rounded'] or 0) > 0 for r in rows),
            'post_exact_source_pts': len(post),
            'quiet_masks_neutral': bool(post) and all(r['sure_percent_rounded'] == 0 for r in post),
            'quiet_render_p95_le_0_2_p999_le_1': bool(post) and all(r['halo_roi']['p95'] <= .2 and r['halo_roi']['p99.9'] <= 1. for r in post),
            'outside_max_p95': max((r['outside']['p95'] for r in post), default=None)}
    return rows, gate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--profile-from', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=('sources', 'guide-only', 'integrated'), required=True)
    p.add_argument('--count', type=int)
    p.add_argument('--timeout', type=int, default=600)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--trace', action='store_true', help='nouveau binaire --trace-scene-layers, pas un chrono')
    p.add_argument('--grade-at-screen', action='store_true', help='grade final, même SPAN/RIFE/calques et même guide')
    args = p.parse_args()
    sources, guide_only = args.mode == 'sources', args.mode == 'guide-only'
    count = args.count if args.count is not None else (150 if sources else 48)
    if not 1 <= count <= 240:
        p.error('nombre de captures 1…240')
    reference, out = args.reference.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    tags = ('base', 'guided') if sources else ('base', 'guided', 'control-base', 'control')
    commands, proofs, captures = {}, {}, {}
    for tag in tags:
        settings = out/f'reglages-{tag}'
        configure(reference, settings, tag, guide_only)
        original = json.loads((reference/f'{tag}.command.json').read_text())
        command = derive(original, settings, out, tag, count, sources)
        if args.trace:
            command.append('--trace-scene-layers')
        if args.grade_at_screen:
            command.append('--grade-at-screen')
        commands[tag] = command
        (out/f'{tag}.command.json').write_text(json.dumps(command, indent=2))
    if args.dry_run:
        return 0
    fixture_dir = Path(commands['base'][2]).parent
    fixture = json.loads((fixture_dir/'manifest.json').read_text())
    pts = source_pts(fixture_dir/'pulse.mkv')
    amplitude = fixture['scenarios']['pulse']['amplitude_codes']
    if len(pts) != len(amplitude) or len(set(pts)) != len(pts):
        raise ValueError('fixture PTS non exacte')
    env = player_environment(args.profile_from.resolve())
    env['SDL_VIDEODRIVER'] = 'wayland'
    for tag, command in commands.items():
        log = out/f'{tag}.log'
        run(command, log, args.timeout, env)
        text = log.read_text(errors='replace')
        verify_settings(out/f'reglages-{tag}'/'play.toml', guide_only)
        proofs[tag] = validate_log(text, guide_only, args.grade_at_screen)
        if args.trace and 'trace calques : activée' not in text:
            raise ValueError('diagnostic calques demandé mais non activé par le binaire')
        records = capture_records(text, source_only=False)
        if sources:
            captures[tag] = source_records(records, pts, amplitude, out)
        else:
            captures[tag] = [{**r, **classify_synthetic(r, pts, amplitude if tag in ('base', 'guided') else [0]*len(pts))} for r in records]
        (out/'proofs.json').write_text(json.dumps(proofs, ensure_ascii=False, indent=2))
    if sources:
        rows, gate = source_pairs(captures['base'], captures['guided'], out, fixture)
        if args.grade_at_screen:
            gate['screen_scope'] = bool(captures['guided']) and all(r['effect_where'] == 'écran' for r in captures['guided'].values())
        result = {'mode': args.mode, 'grade_route': 'screen' if args.grade_at_screen else 'prewarp',
                  'proofs': proofs, 'captures': captures, 'comparisons': rows, 'gate': gate}
        good = gate['positive_mask'] and gate['post_exact_source_pts'] >= 5 and gate['quiet_masks_neutral'] and gate['quiet_render_p95_le_0_2_p999_le_1']
        if args.grade_at_screen:
            good = good and gate['screen_scope']
    else:
        def compare_synthetic(a, b):
            key = lambda r: (r['pts_us'], r['t_num'], r['t_den'])
            left, right = ({key(r): r for r in captures[tag]} for tag in (a, b))
            if len(left) != len(captures[a]) or len(right) != len(captures[b]):
                raise ValueError('PTS/fraction synthétique dupliqué')
            rows = []
            for k in sorted(left.keys() & right.keys()):
                aa, bb = left[k], right[k]
                if (aa['source_left_pts_us'], aa['source_right_pts_us'], aa['left'], aa['right']) != (bb['source_left_pts_us'], bb['source_right_pts_us'], bb['left'], bb['right']):
                    raise ValueError('paire synthétique divergente au même PTS')
                rows.append({**bb, **compare(out/aa['file'], out/bb['file'], bb['center_index'], fixture)})
            return rows
        rows, control = compare_synthetic('base', 'guided'), compare_synthetic('control-base', 'control')
        route = 'screen' if args.grade_at_screen else 'prewarp'
        gate = motion_gate(route, captures['guided'], captures['control'], rows, control)
        result = {'mode': args.mode, 'grade_route': route, 'proofs': proofs, 'captures': captures, 'comparisons': rows, 'control_comparisons': control, 'gate': gate}
        good = gate['valid']
    (out/'rapport.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(result['grade_route'], args.mode, good, gate)
    return int(not good)


if __name__ == '__main__':
    raise SystemExit(main())
