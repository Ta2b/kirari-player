#!/usr/bin/env python3
"""Apparie la trace des calques/plaque de deux lectures par époque et PTS exacts.

Les tickets du backend sont locaux à une exécution ; seuls les plans/masques,
les affines, l'état de lecture et les clés réellement copiées sont comparables.
L'écart 0,05 px travail est un repère de diagnostic, jamais une porte d'image.
"""
import argparse
import json
import math
from pathlib import Path
import re


SOURCE = r'(?P<epoch>\d+):(?P<id>\d+)@(?P<pts>-?\d+)'
SOURCE_WORD = r'\d+:\d+@-?\d+'
AFFINE = r'\[([^\]]+)\]'
PLAN = re.compile(r'^(\d+)x(\d+)@(\d+) (\d+)x(\d+) part ([^ ]+) masque ([0-9a-f]{16}) affine '+AFFINE+'$')
PAIR = re.compile(r'trace calques : paire ('+SOURCE_WORD+r')→('+SOURCE_WORD+r') carte (\S+) ticket (\d+) (.*)$')
PLATE = re.compile(r'trace plaque : (\S+) source ('+SOURCE_WORD+r'|-) clé copiée ('+SOURCE_WORD+r'|-) clé prévue ('+SOURCE_WORD+r'|-) (.*)$')
APPLY = re.compile(r'trace calques : (?:plan (primaire|secondaire) composé|composés) paire ('+SOURCE_WORD+r')→('+SOURCE_WORD+r') t (\S+)(?: (fusionnés))?$')


def source(text):
    if text == '-':
        return None
    got = re.fullmatch(SOURCE, text)
    if not got:
        raise ValueError(f'identité source non valide : {text}')
    return {key: int(value) for key, value in got.groupdict().items()}


def affine(text):
    values = [float(value) for value in text.split(',')]
    if len(values) != 6 or not all(math.isfinite(value) for value in values):
        raise ValueError('affine de trace invalide')
    return values


def plan(text):
    got = PLAN.fullmatch(text)
    if not got:
        return {'absent': text}
    cols, rows, tile, w, h, share, digest, camera = got.groups()
    fraction = float(share)
    if not math.isfinite(fraction) or min(int(cols), int(rows), int(tile), int(w), int(h)) <= 0:
        raise ValueError('grille/part de plan invalide')
    return {'grid': [int(cols), int(rows), int(tile)], 'work': [int(w), int(h)], 'share': fraction,
            'mask': digest, 'affine': affine(camera)}


def key_pair(left, right):
    return left['epoch'], left['pts'], right['epoch'], right['pts']


def parse_log(path):
    pairs, plate, applied = {}, {}, {}
    activated = False
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if 'trace calques : activée' in line:
            activated = True
            continue
        if match := PAIR.search(line):
            a, b, read, ticket, details = match.groups()
            left, right = source(a), source(b)
            key = key_pair(left, right)
            if key in pairs:
                raise ValueError(f'paire de trace dupliquée : {key}')
            row = {'left': left, 'right': right, 'read': read, 'ticket': int(ticket)}
            if ' primaire ' in details and ' secondaire ' in details:
                head, primary = details.split(' primaire ', 1)
                primary, secondary = primary.split(' secondaire ', 1)
                row.update(primary=plan(primary), secondary=plan(secondary))
                row['scene'] = head
                # L'affine de la carte, distincte de la caméra validée du plan.
                scene_part = head.split(' voisin ', 1)[0]
                if got := re.search(r'ajustée (\S+) affinée (\S+) résidu (\S+) tuiles (\d+) coupe (\S+) fondu (\S+)', scene_part):
                    row['scene_flags'] = [got[1], got[2], got[5], got[6]]
                    row['scene_residual'] = [float(got[3]), int(got[4])]
                if got := re.search(r' affine '+AFFINE, scene_part):
                    row['scene_affine'] = affine(got[1])
            else:
                row.update(primary={'absent': details}, secondary={'absent': '-'})
            pairs[key] = row
        elif match := PLATE.search(line):
            action, src, copied, pending, details = match.groups()
            at = source(src)
            record = {'action': action, 'source': at, 'copied_key': source(copied), 'pending_key': source(pending),
                      'details': details}
            if got := re.search(r'affine clé→b '+AFFINE, details):
                record['affine'] = affine(got[1])
            if got := re.search(r'prête (\S+)', details):
                record['ready'] = got[1]
            if details.startswith('motif '):
                record['reason'] = details[6:]
            if at:
                plate.setdefault((at['epoch'], at['pts']), []).append(record)
        elif match := APPLY.search(line):
            plane, a, b, t, fused = match.groups()
            key = key_pair(source(a), source(b))
            applied.setdefault(key, []).append({'plane': plane or 'primaire', 't': float(t), 'fused': bool(fused)})
    if not activated or not pairs:
        raise ValueError(f'aucune trace réelle activée dans {path}')
    for key, row in pairs.items():
        row['plate'] = plate.get((row['right']['epoch'], row['right']['pts']), [])
        row['applied'] = applied.get(key, [])
    return pairs


def displacement(a, b, width, height):
    if a is None or b is None:
        return None
    return max(math.hypot((a[0]-b[0]) + (a[1]-b[1])*x + (a[2]-b[2])*y,
                          (a[3]-b[3]) + (a[4]-b[4])*x + (a[5]-b[5])*y)
               for x in (0, width-1) for y in (0, height-1))


def compare_pair(a, b, width, height, epsilon=.05):
    material, exact, geometry = [], [], {}
    if a is None or b is None:
        return {'material': ['trace-paire-absente'], 'exact': ['trace-paire-absente'], 'geometry': {}}
    def different(label, aa, bb, important=True):
        if aa != bb:
            exact.append(label)
            if important:
                material.append(label)
    def geometry_difference(label, aa, bb, w=width, h=height):
        delta = displacement(aa, bb, w, h)
        geometry[label] = delta
        different(label, aa, bb, (aa is None) != (bb is None) or (delta is not None and delta >= epsilon))
    different('identité-source', (a['left'], a['right']), (b['left'], b['right']))
    different('carte-disponibilité', a['read'], b['read'])
    different('carte-qualification', a.get('scene_flags'), b.get('scene_flags'))
    different('carte-résidu', a.get('scene_residual'), b.get('scene_residual'), False)
    # Le ticket seul ne prouve pas un changement de carte entre processus.
    geometry_difference('affine-carte', a.get('scene_affine'), b.get('scene_affine'))
    for label in ('primary', 'secondary'):
        aa, bb = a[label], b[label]
        different(label+'-absence', aa.get('absent'), bb.get('absent'))
        different(label+'-grille', (aa.get('grid'), aa.get('work')), (bb.get('grid'), bb.get('work')))
        different(label+'-masque', aa.get('mask'), bb.get('mask'))
        different(label+'-part', aa.get('share'), bb.get('share'), False)
        w, h = aa.get('work', [width, height])
        geometry_difference(label+'-affine', aa.get('affine'), bb.get('affine'), w, h)
    pa, pb = a['plate'], b['plate']
    summary = lambda events: [(r['action'], r['copied_key'], r['pending_key'], r.get('ready'), r.get('reason')) for r in events]
    different('plaque-actions-clés', summary(pa), summary(pb))
    for i, (aa, bb) in enumerate(zip(pa, pb)):
        if aa['action'] == bb['action']:
            geometry_difference(f'plaque-affine-{i}', aa.get('affine'), bb.get('affine'))
    different('calques-compositions', a['applied'], b['applied'])
    return {'material': material, 'exact': exact, 'geometry': geometry}


def compare_logs(base, guided, width, height, epsilon=.05, report=None):
    left, right = parse_log(base), parse_log(guided)
    rows = []
    for key in sorted(left.keys() | right.keys(), key=lambda k: (k[2], k[3], k[0], k[1])):
        a, b = left.get(key), right.get(key)
        delta = compare_pair(a, b, width, height, epsilon)
        rows.append({'key': list(key), 'base': a, 'guided': b, **delta})
    first_exact = next((r['key'] for r in rows if r['exact']), None)
    first_material = next((r['key'] for r in rows if r['material']), None)
    quality = []
    if report is not None:
        data = json.loads(report.read_text())
        for item in data['comparisons']:
            matches = [r for r in rows if r['key'][1] == item['source_left_pts_us'] and r['key'][3] == item['source_right_pts_us']]
            if len(matches) > 1:
                raise ValueError('PTS source ambigus dans la trace')
            row = matches[0] if matches else None
            quality.append({'pts_us': item['pts_us'], 'quiet': item['both_quiet'], 'halo_p95': item['halo_roi']['p95'],
                            'halo_p999': item['halo_roi']['p99.9'], 'outside_p95': item['outside']['p95'],
                            'gate_quiet': not item['both_quiet'] or (item['halo_roi']['p95'] <= .2 and item['halo_roi']['p99.9'] <= 1),
                            'trace_pair': row['key'] if row else None, 'trace_material': row['material'] if row else None})
    return {'total_pairs': len(rows), 'common_pairs': len(left.keys() & right.keys()), 'first_exact_difference': first_exact,
            'first_material_difference': first_material, 'diagnostic_epsilon_px_work': epsilon,
            'pairs': rows, 'quality_links': quality,
            'first_quiet_image_gate_failure': next((r for r in quality if not r['gate_quiet']), None)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'guided', 'out'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--report', type=Path, help='optionnel : comparer les vraies captures et PTS de cette même exécution')
    p.add_argument('--work-width', type=int, default=1920)
    p.add_argument('--work-height', type=int, default=1080)
    p.add_argument('--epsilon', type=float, default=.05)
    p.add_argument('--expect-identical', action='store_true')
    args = p.parse_args()
    if min(args.work_width, args.work_height) <= 0 or not math.isfinite(args.epsilon) or args.epsilon <= 0:
        p.error('dimensions/epsilon positif finis requis')
    result = compare_logs(args.base, args.guided, args.work_width, args.work_height, args.epsilon, args.report)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print('paires communes', result['common_pairs'], 'première divergence exacte', result['first_exact_difference'],
          'matérielle', result['first_material_difference'])
    return int(not result['common_pairs'] or (args.expect_identical and result['first_material_difference'] is not None))


if __name__ == '__main__':
    raise SystemExit(main())
