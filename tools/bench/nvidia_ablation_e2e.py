"""Banc NVIDIA d'une ablation isolée : deux chauffes, ABBA, preuves du mode et des PTS réellement visibles.

Lancer sous le verrou GPU du chantier. Le banc ne modifie pas le mode écran ni les réglages utilisateur,
ne construit aucun plan et n'accepte ni repli ni option inactive. Les chronos ne qualifient pas la qualité.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tomllib

from banc_resume import COLUMNS, FEEDBACK, SCREEN_COLUMNS, MIN_TOURS, percentile

sys.path.insert(0, str(Path(__file__).resolve().parent / 'zml'))
from lecture import configuration, player_environment, run

MOTIONS = {'rife425': 'rife_v4.25.onnx', 'rife422': 'rife_v4.22_lite.onnx', 'drba': 'rife_v4.22_lite.onnx'}
FACTORS = {60: 2.5, 120: 5, 165: 7}
ABLATIONS = ('no-fused-graphs', 'rife-encode-all', 'no-span-reuse', 'rife-at-slot', 'span-b-ahead')
RIFE_ONLY = {'rife-encode-all', 'rife-at-slot', 'span-b-ahead'}
STATS_COLUMNS = COLUMNS + FEEDBACK
NO_PTS = -(2 ** 63)
MIN_FEEDBACK = .90
MIN_COMMON_PTS = .90


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('kirari', 'models', 'video', 'out', 'profile-from'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--ablation', choices=ABLATIONS, action='append', required=True)
    p.add_argument('--motion', choices=MOTIONS, default='rife425')
    p.add_argument('--temporal-fix', choices=['light', 'off'], default='light')
    p.add_argument('--seconds', type=float, default=12)
    p.add_argument('--start', type=float, default=0)
    p.add_argument('--hz', type=int, choices=FACTORS, default=165)
    p.add_argument('--gpu', default='4070 Ti', help='substring du GPU attendu')
    p.add_argument('--window', help='WxH, sinon plein écran')
    p.add_argument('--rounds', type=int, default=1, help='ABBA mesurés après une chauffe A puis B')
    p.add_argument('--timeout', type=int, default=1200)
    p.add_argument('--grade', action='store_true')
    p.add_argument('--system-hdr', action='store_true')
    p.add_argument('--scene-map', action='store_true', help='carte NVOF identique des deux côtés (off par défaut)')
    a = p.parse_args(argv)
    if len(a.ablation) != 1:
        p.error('exactement une ablation par essai')
    a.ablation = a.ablation[0]
    if a.ablation in RIFE_ONLY and a.motion == 'drba':
        p.error('cette ablation exige RIFE mouvement, pas DistilDRBA')
    if a.ablation == 'span-b-ahead' and a.temporal_fix != 'off':
        p.error('--span-b-ahead est inactif avec TemporalFix : --temporal-fix off des deux côtés est obligatoire')
    if not math.isfinite(a.start) or a.start < 0 or not math.isfinite(a.seconds) or not 5 <= a.seconds <= 120:
        p.error('--start positif et --seconds de 5 à 120 s, valeurs finies')
    if not 1 <= a.rounds <= 5 or a.timeout <= a.seconds:
        p.error('--rounds de 1 à 5 et --timeout supérieur à la durée de lecture')
    if a.window and not re.fullmatch(r'[1-9]\d*x[1-9]\d*', a.window):
        p.error('--window doit être WxH avec dimensions entières positives')
    if not a.gpu:
        p.error('--gpu doit préciser le matériel attendu')
    return a


def pass_order(rounds):
    return [(False, True), (True, True)] + [(b, False) for _ in range(rounds) for b in (False, True, True, False)]


def groups(log, regex):
    return [tuple(int(x) for x in match) for match in re.findall(regex, log)]


def mode_evidence(log, a, changed):
    errors = []
    ablation = a.ablation
    expected = (int(not (changed and ablation == 'no-span-reuse')),
                int(changed and ablation == 'rife-encode-all'), int(changed and ablation == 'rife-at-slot'),
                int(changed and ablation == 'span-b-ahead'))
    flags = groups(log, r'diagnostic ablation : réemploi SPAN ([01]), encodages RIFE tous ([01]), '
                        r'RIFE au slot ([01]), SPAN B en avance ([01])')
    evidence = {'expected_mode': expected, 'actual_modes': flags}
    if not flags or any(f != expected for f in flags):
        errors.append('mode réel de l’étage absent ou différent du seul facteur demandé')
    if ablation == 'rife-encode-all':
        enc = groups(log, r'RIFE : encodage repris sur (\d+) passes, B seule sur (\d+), A et B sur (\d+) après '
                          r'une paire sans passe et (\d+) à froid')
        evidence['encodes_announced'] = enc  # le backend peut invalider une annonce si sa zone a changé
        if not enc or sum(sum(v) for v in enc) == 0:
            errors.append('aucune passe d’encodage RIFE comptée')
        elif changed and (any(k or f or g for k, f, g, _ in enc) or not sum(v[3] for v in enc)):
            errors.append('des encodages RIFE encore repris ou aucune passe à froid')
        elif not changed and not sum(k + f for k, f, _, _ in enc):
            errors.append('témoin sans réemploi RIFE : ablation inapplicable à cet extrait')
    elif ablation == 'no-span-reuse':
        span = groups(log, r'SPAN repris : (\d+) sur (\d+) images')
        evidence['span_whole_reuse'] = span
        if not span or not sum(n for _, n in span) or any(k > n for k, n in span):
            errors.append('aucune mesure valide du réemploi SPAN entier')
        elif changed and any(k for k, _ in span):
            errors.append('SPAN entier encore repris')
        elif not changed and not sum(k for k, _ in span):
            errors.append('témoin sans dessins repris : ablation inapplicable à cet extrait')
    elif ablation == 'rife-at-slot':
        early = groups(log, r'RIFE : (\d+) passes enfilées à l\'arrivée de (\d+) paires, sans attendre leur slot')
        evidence['rife_early'] = early
        if not early:
            errors.append('compteur de passes RIFE avant slot absent')
        elif changed and any(p or n for p, n in early):
            errors.append('des passes RIFE encore enfilées avant slot')
        elif not changed and (not sum(p for p, _ in early) or not sum(n for _, n in early)):
            errors.append('témoin sans passe en avance : ablation inapplicable à cet extrait')
    elif ablation == 'span-b-ahead':
        entries = re.findall(r"SPAN B : (\d+) lancés avant le premier slot, (\d+) parvenus à une soumission "
                             r"d'écriture, ([\d.]+) ms", log)
        ahead = [(int(p), int(n), float(t)) for p, n, t in entries]
        evidence['span_b_ahead'] = ahead
        if changed and (not ahead or not sum(p for p, _, _ in ahead) or not sum(n for _, n, _ in ahead) or
                        not sum(t for _, _, t in ahead) or any(n > p for p, n, _ in ahead)):
            errors.append('aucune avance SPAN B réellement soumise : recette/extrait inapplicable')
        if not changed and ahead:
            errors.append('SPAN B en avance présent dans le témoin')
    elif ablation == 'no-fused-graphs':
        engines = ['DistilDRBA fusionné' if a.motion == 'drba' else 'RIFE fusionné']
        if a.temporal_fix == 'light':
            engines.append('TemporalFix fusionné')
        global_mode = 'TensorRT : --no-fused-graphs,' in log
        if global_mode != changed:
            errors.append('capacité/mode réel --no-fused-graphs du backend non confirmé')
        graph_counters = {}
        for engine in engines:
            e = re.escape(engine)
            direct = groups(log, e + r' : graphes CUDA désactivés, (\d+) lancements directs, (\d+) rejeux, '
                            r'(\d+) captures, (\d+) refusées, (\d+) rejeux refusés, (\d+) lancements directs faute de place')
            normal = groups(log, e + r' : graphes CUDA, (\d+) rejeux, (\d+) captures, (\d+) refusées, '
                            r'(\d+) rejeux refusés, (\d+) lancements directs faute de place')
            activated = engine + ' : --no-fused-graphs, exécution directe après qualification' in log
            graph_counters[engine] = {'direct': direct, 'normal': normal, 'activated': activated}
            if changed:
                if not activated or not direct or normal or not sum(v[0] for v in direct) or any(
                        any(v[1:]) for v in direct):
                    errors.append(f'{engine} : mode direct non prouvé ou capture/rejeu après qualification')
            elif activated or direct or not normal or not sum(v[0] for v in normal) or not sum(v[1] for v in normal):
                errors.append(f'{engine} : témoin sans captures et rejeux réellement exercés')
        evidence['persisting_graphs'] = graph_counters
    if ablation != 'no-fused-graphs' and 'TensorRT : --no-fused-graphs,' in log:
        errors.append('une autre ablation des graphes est active')
    return evidence, errors


def strict_tsv(path, columns):
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f, delimiter='\t')
        if reader.fieldnames != columns:
            raise ValueError(f'{path}: en-tête inattendu')
        rows = list(reader)
        if not rows or any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError(f'{path}: relevé vide ou incomplet')
    return rows


def presentation_evidence(base):
    rows = strict_tsv(Path(f'{base}.tsv'), STATS_COLUMNS)
    screen = strict_tsv(Path(f'{base}.screen.tsv'), SCREEN_COLUMNS)
    stamps = {int(r['seq']): int(r['presented_us']) for r in screen}
    refresh = {int(r['seq']): int(r['refresh_ns']) for r in screen}
    if len(stamps) != len(screen) or any(seq <= 0 or stamp < 0 for seq, stamp in stamps.items()):
        raise ValueError('retours écran invalides ou dupliqués')
    errors = []
    fresh = [r for r in rows if r['fresh'] == '1']
    if len(fresh) < 2 or any(r['fresh'] not in ('0', '1') for r in rows):
        raise ValueError('relevé sans images neuves valides')
    pts = [int(r['pts_us']) for r in fresh]
    if any(p == NO_PTS or p < 0 for p in pts) or any(a >= b for a, b in zip(pts, pts[1:])):
        errors.append('PTS des images neuves absents ou non croissants')
    if any(r['level'] != 'wayland' for r in fresh):
        errors.append('le niveau Wayland n’est pas celui des images neuves')
    ids = [int(r['present_id']) for r in fresh]
    if any(i <= 0 for i in ids) or len(set(ids)) != len(ids):
        errors.append('identifiants de présentation neuve non uniques')
    confirmed = {}
    for row in sorted(rows, key=lambda r: int(r['present_id'])):
        stamp = stamps.get(int(row['present_id']), 0)
        if stamp:
            confirmed[stamp] = row  # comme banc_resume : dernier en cas de stamp partagé
    visible = sorted((stamp, r) for stamp, r in confirmed.items() if r['fresh'] == '1')
    visible_pts = [int(r['pts_us']) for _, r in visible]
    refresh_ns = [refresh[int(r['present_id'])] for _, r in visible if refresh[int(r['present_id'])] > 0]
    coverage = len(visible) / len(fresh)
    if coverage < MIN_FEEDBACK:
        errors.append('moins de 90 % des images neuves confirmées par le compositeur')
    if any(a >= b for a, b in zip(visible_pts, visible_pts[1:])):
        errors.append('PTS confirmés non croissants')
    intervals = [b[0] - a[0] for a, b in zip(visible, visible[1:])]
    host_span = int(fresh[-1]['host_us']) - int(fresh[0]['host_us'])
    if host_span <= 0:
        errors.append('temps hôte des images neuves invalide')
    return {'fresh': len(fresh), 'feedback': len(visible), 'coverage': coverage,
            'first_pts_us': pts[0], 'last_pts_us': pts[-1], 'media_span_us': pts[-1] - pts[0],
            'confirmed_pts': visible_pts, 'host_span_us': host_span,
            'screen_hz': 1e9 / statistics.median(refresh_ns) if refresh_ns else None,
            'visible_fps': (len(visible) - 1) * 1e6 / (visible[-1][0] - visible[0][0]) if len(visible) > 1 else None,
            **{f'visible_p{p}_ms': percentile(intervals, p) / 1000 if intervals else None for p in (50, 95, 99)},
            'dropped': int(rows[-1]['dropped']), 'missing': int(rows[-1]['missing']),
            'discarded_fresh': sum(stamps.get(i) == 0 for i in ids), 'unanswered_fresh': sum(i not in stamps for i in ids),
            'validation': errors}


def recipe_signature(log, result, a):
    errors = []
    span = re.findall(r'SPAN FP16 natif chargé : ([^\n]+)', log)
    winograd = re.findall(r'SPAN FP16 : Winograd vertical (retenu|écarté)', log)
    tfix = re.findall(r'TemporalFix fusionné chargé : ([^\n]+)', log)
    motion_name = 'DistilDRBA' if a.motion == 'drba' else 'RIFE'
    motion = re.findall(rf'{motion_name} fusionné chargé : ([^\n]+)', log)
    motion_counts = re.findall(rf'{motion_name} ×([\d.]+) : (\d+) paires, (\d+) interpolées', log)
    if result.get('engine', '').lower() != 'cuda' or result.get('span_variant') != 'FP16 native' or not span:
        errors.append('moteur CUDA/SPAN FP16 natif non confirmé')
    if a.gpu not in result.get('gpu', '') or result.get('work_height') != 1080 or not result.get('driver'):
        errors.append('GPU/pilote/taille de travail inattendus ou absents')
    if not motion or not motion_counts or any(float(f) != FACTORS[a.hz] or int(i) <= 0 for f, _, i in motion_counts):
        errors.append('mouvement fusionné et facteur demandé non confirmés')
    if 'lecture sans elle' in log or 'RIFE à la place' in log or 'repli Vulkan' in log:
        errors.append('repli de recette pendant la lecture')
    stages = sorted({s.get('name') for s in result.get('gpu_stage', []) if s.get('name') and s.get('count', 0) > 0})
    if not stages:
        errors.append('profil GPU réel absent')
    outputs = re.findall(r'(?:SDR output|HDR10 output \(PQ BT\.2020\))[^\n]*', log)
    if not outputs or (not a.system_hdr and any(not s.startswith('SDR output') for s in outputs)):
        errors.append('sortie réelle SDR/HDR non confirmée')
    if not outputs or any((' · grade' in s and 'unavailable' not in s and 'off:' not in s) != a.grade for s in outputs):
        errors.append('grade réel non conforme aux réglages isolés')
    scene_off = 'sans --scene-map, pas de carte de la scène' in log
    if (not a.scene_map and not scene_off) or (a.scene_map and (scene_off or not re.search(
            r'carte de la scène : [1-9]\d* paires lancées', log))):
        errors.append('état réel de la carte NVOF non confirmé')
    if a.temporal_fix == 'light':
        if not tfix or not re.search(r'stabilisation temporelle light fusionnée :[^\n]*réseau à demi-taille', log) or not any(
                'TemporalFix fusionné fenêtre' in n for n in stages):
            errors.append('TemporalFix Light demi-taille fusionné non confirmé')
    elif tfix or any('TemporalFix' in n for n in stages):
        errors.append('TemporalFix actif dans la recette explicitement off')
    routes = []
    if a.motion == 'drba':
        if 'DistilDRBA fusionné : quatre moteurs' not in log:
            errors.append('découpe DistilDRBA non confirmée')
        routes = re.findall(r'DistilDRBA : bloc natif (retenu|écarté)', log)
        if not routes:
            errors.append('choix du bloc natif DistilDRBA non annoncé')
    else:
        if result.get('rife_model') not in (MOTIONS[a.motion], Path(MOTIONS[a.motion]).stem) or not re.search(
                r'RIFE mouvement : [1-9]\d* passes', log):
            errors.append('modèle ou variante mouvement RIFE non confirmé')
        kept = re.findall(r'RIFE natif (?:retenu|repris du verdict gardé) \((\d+×\d+), ([^;\n]+);', log)
        tails = re.findall(r'RIFE natif, fin du dernier bloc :[^\n]*?, (fondue|à part) gardée', log)
        for size, route in kept:
            tail = re.search(r', fin (fondue|à part)$', route)
            routes.append((size, re.sub(r', fin (?:fondue|à part)$', '', route), tail[1] if tail else (tails[-1] if tails else 'non annoncée')))
        if not routes and re.search(r'RIFE natif écarté', log):
            routes = ['TensorRT']
        if not routes:
            errors.append('route exacte des blocs RIFE non annoncée')
    hz = re.findall(r'([\d.]+) Hz mesurés', log)
    if not hz or abs(float(hz[-1]) - a.hz) > .5:
        errors.append('mode physique mesuré par le compositeur non confirmé')
    return [result.get(k) for k in ('engine', 'gpu', 'driver', 'work_height', 'span_variant', 'rife_model')] + [
        sorted(span), sorted(winograd), sorted(tfix), sorted(motion), routes, stages, sorted(outputs), scene_off], errors


def assess(base, a, changed):
    log = Path(f'{base}.log').read_text(errors='replace')
    with Path(f'{base}.toml').open('rb') as f:
        result = tomllib.load(f)
    mode, errors = mode_evidence(log, a, changed)
    signature, recipe_errors = recipe_signature(log, result, a)
    presented = presentation_evidence(base)
    errors += recipe_errors + presented['validation']
    if abs(presented['first_pts_us'] - a.start * 1e6) > 100_000 or abs(
            presented['media_span_us'] - a.seconds * 1e6) > 250_000:
        errors.append('fenêtre média réellement jouée différente de la demande')
    if abs(result.get('new_frames', -999) - presented['fresh']) > 2:
        errors.append('compteur d’images neuves TOML incompatible avec les PTS')
    if presented['screen_hz'] is None or abs(presented['screen_hz'] - a.hz) > .5:
        errors.append('fréquence physique non confirmée dans les retours écran')
    return {**result, 'mode_evidence': mode, 'recipe_signature': signature, 'presentation': presented,
            'validation': errors}


def compare_runs(a, b):
    errors = []
    if a.get('recipe_signature') != b.get('recipe_signature') or not a.get('recipe_signature'):
        errors.append('recette réelle modifiée entre passages (route native, modèle, profil ou GPU)')
    ap, bp = a.get('presentation', {}), b.get('presentation', {})
    left, right = set(ap.get('confirmed_pts', [])), set(bp.get('confirmed_pts', []))
    common = len(left & right)
    coverage = common / min(len(left), len(right)) if left and right else 0
    if coverage < MIN_COMMON_PTS:
        errors.append('moins de 90 % des PTS confirmés du plus petit passage en commun')
    if not ap or not bp or abs(ap['first_pts_us'] - bp['first_pts_us']) > 100_000 or abs(
            ap['last_pts_us'] - bp['last_pts_us']) > 100_000:
        errors.append('bornes média incompatibles entre passages')
    return {'common_pts': common, 'common_coverage': coverage, 'validation': errors}


def configure(data, a):
    configuration(data, 'cuda')
    path = data / 'play.toml'
    text = path.read_text()
    if a.temporal_fix == 'light':
        text = text.replace('span_precision = "balanced"',
                            'span_precision = "balanced"\ntemporal_fix = "light"\ntemporal_fix_full = false')
    else:
        text = text.replace('span_precision = "balanced"', 'span_precision = "balanced"\ntemporal_fix = "off"')
    text = text.replace('smooth_motion = false',
                        'smooth_motion = false\nspan_order = "after"\nmotion_720p = false\nmotion_precision = "balanced"')
    if a.grade:
        text = text.replace('[grade]\nenabled = false', '[grade]\nenabled = true')
    path.write_text(text)


def command(a, base, data, changed):
    span = a.models / 'onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx'
    args = [str(a.kirari), 'play', str(a.video), '--debug', '--mute', '--no-resume', '--trt-cache-only',
            f'--window={a.window}' if a.window else '--fullscreen', '--present=wayland', f'--start={a.start}',
            f'--seconds={a.seconds}', '--work-height=1080', f'--model={span}', f'--rife={FACTORS[a.hz]}',
            f'--motion={"drba" if a.motion == "drba" else "rife"}', f'--rife-model={a.models / "rife" / MOTIONS[a.motion]}',
            f'--data-dir={data}', f'--stats={base}.tsv', f'--bench-out={base}.toml']
    if not a.system_hdr:
        args.append('--sdr')
    if not a.scene_map:
        args.append('--no-scene-map')
    if changed:
        args.append('--' + a.ablation)
    return args


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def summarize(results):
    measured = [r for r in results if not r['warmup'] and not r['validation']]
    out = {'measured_passes': len(measured), 'metrics': {}}
    for label, extract in [('visible_fps', lambda r: r['presentation']['visible_fps']),
                           ('visible_p95_ms', lambda r: r['presentation']['visible_p95_ms']),
                           ('visible_p99_ms', lambda r: r['presentation']['visible_p99_ms']),
                           ('losses', lambda r: r['presentation']['dropped'] + r['presentation']['missing']),
                           ('submit_interval_p95_us', lambda r: r.get('interval_p95_us')),
                           ('submit_interval_p99_us', lambda r: r.get('interval_p99_us'))]:
        a = [extract(r) for r in measured if not r['changed']]
        b = [extract(r) for r in measured if r['changed']]
        if not a or not b or any(v is None for v in a + b):
            continue
        delta = statistics.median(b) - statistics.median(a)
        noise = max(max(a) - min(a), max(b) - min(b))
        verdict = 'exploratoire' if min(len(a), len(b)) < MIN_TOURS else 'bruit' if abs(delta) <= 2 * noise else 'écart à qualifier'
        direction = 'ablation meilleure' if (delta > 0 if label == 'visible_fps' else delta < 0) else (
            'égalité' if delta == 0 else 'ablation moins bonne')
        out['metrics'][label] = {'base': a, 'ablation': b, 'delta_median': delta, 'noise_range': noise,
                                 'verdict': verdict, 'direction': direction}
    out['gpu_stages'] = {}
    for name in sorted({s['name'] for row in measured for s in row.get('gpu_stage', [])}):
        def values(changed):
            return [{k: s[k] for k in ('count', 'median_ms', 'p95_ms', 'total_ms') if k in s}
                    for row in measured if row['changed'] == changed for s in row.get('gpu_stage', []) if s['name'] == name]
        out['gpu_stages'][name] = {'base': values(False), 'ablation': values(True)}
    out['quality_qualified'] = False  # aucun oracle vidéo n'est produit par ce banc de cadence
    return out


def main(argv=None):
    a = parse_args(argv)
    for name in ('kirari', 'models', 'video', 'out', 'profile_from'):
        setattr(a, name, getattr(a, name).resolve())
    span = a.models / 'onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx'
    rife = a.models / 'rife' / MOTIONS[a.motion]
    for path in (a.kirari, a.video, span, rife):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not (a.profile_from / 'profil').is_dir():
        raise FileNotFoundError(f'profil isolé existant requis : {a.profile_from / "profil"}')
    a.out.mkdir(parents=True, exist_ok=False)
    env = player_environment(a.profile_from)
    env['SDL_VIDEODRIVER'] = 'wayland'
    manifest = {'configuration': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                'files_sha256': {str(p): digest(p) for p in (a.kirari, a.video, span, rife)},
                'pass_order': pass_order(a.rounds), 'factor': FACTORS[a.hz]}
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    results, comparisons = [], []
    def save():
        (a.out / 'resultats.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))
        (a.out / 'comparaisons.json').write_text(json.dumps(comparisons, indent=2, ensure_ascii=False))
    for i, (changed, warmup) in enumerate(pass_order(a.rounds), 1):
        tag = f'{i:02d}-{a.ablation if changed else "base"}{"-chauffe" if warmup else ""}'
        base, data = a.out / tag, a.out / f'reglages-{tag}'
        configure(data, a)
        argv = command(a, base, data, changed)
        (a.out / f'{tag}.command.json').write_text(json.dumps(argv, indent=2))
        print(tag, flush=True)
        try:
            run(argv, Path(f'{base}.log'), a.timeout, env)
            result = assess(base, a, changed)
        except (OSError, ValueError, KeyError, RuntimeError) as e:
            result = {'validation': [str(e)]}
        result.update(tag=tag, changed=changed, warmup=warmup)
        if not warmup and not result['validation']:
            for previous in results:
                if previous['warmup'] or previous['validation']:
                    continue
                paired = compare_runs(previous, result)
                comparisons.append({'a': previous['tag'], 'b': tag, **paired})
                result['validation'] += paired['validation']
        results.append(result)
        save()
        print(tag, result['validation'], flush=True)
        if result['validation']:
            return 1  # pas de chrono qualifié si le facteur ou la fenêtre n'a pas été effectivement exercé
    (a.out / 'synthese.json').write_text(json.dumps(summarize(results), indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
