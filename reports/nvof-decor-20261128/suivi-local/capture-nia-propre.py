#!/usr/bin/env python3
"""Capture GPU Nia en vidéo seule, sans appariement approximatif.

Lancer seulement sur GPU libre et après reconstruction du lecteur Release.
Les tentatives sont séquentielles et bornées ; garder toutes les captures/logs.
"""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import re
import shutil
import sys
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[3]
REFERENCE = ROOT / 'build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128'
PATTERN = re.compile(r'instantané (\S+\.ppm) : pts (\d+) us, paire (\d+)→(\d+), instant (\d+)/(\d+)')
SOURCE_PATTERN = re.compile(r'n:\s*(\d+)\s+pts:[^ ]+\s+pts_time:([0-9.]+)')
TARGET = 1266587000
TARGET_ENDPOINTS = (1266557000, 1266599000)
THRESHOLDS = (1266500000, 1266586000, 1266630000, 1266666000)
VIDEO_ONLY = 'instantané vidéo seule : sans interface ni incrustations'
GRADE_SCREEN = 'grade diagnostic : écran final (grade source avant le warp non installé)'
SETTINGS = '''version = 1
first_run_done = true
[engines]
chosen = ["vulkan", "cuda"]
installed = ["vulkan", "cuda"]
[engines.preferred]
upscale = "cuda"
interpolate = "cuda"
'''


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def source_pts():
    return sorted((int(Decimal(m.group(2)) * 1_000_000), int(m.group(1)))
                  for m in SOURCE_PATTERN.finditer((REFERENCE / 'decode.log').read_text()))


def key(c):
    return c['pts_us'], c['left'], c['right'], c['t_num'], c['t_den']


def exact_candidates(off, on, pts):
    on_keys = {key(c): c for c in on if c.get('grade_route_valid', True)}
    pairs = []
    already = set()
    for c in sorted(off, key=key):
        p, l, r, n, d = key(c)
        if not c.get('grade_route_valid', True) or p in already or key(c) not in on_keys or l == r or not 0 < n < d:
            continue
        endpoints = [(a, b) for (a, i), (b, j) in zip(pts, pts[1:])
                     if j == i + 1 and abs(a*d + (b-a)*n - p*d) <= d]
        if len(endpoints) != 1:
            continue
        if p == TARGET and (n, d, endpoints[0]) != (5, 7, TARGET_ENDPOINTS):
            continue
        pairs.append((c, on_keys[key(c)], endpoints[0]));already.add(p)
    return pairs


def usable_pairs(off, on, sources, pts):
    available = {c['pts_us']: c for c in sources if c['left'] == c['right'] and
                 (c['t_num'], c['t_den']) == (0, 1)}
    candidates = exact_candidates(off, on, pts)
    complete = [(a, b, end) for a, b, end in candidates if all(t in available for t in end)]
    missing = sorted({t for _, _, end in candidates for t in end if t not in available})
    return complete, available, missing


def gate(complete):
    p = {c['pts_us'] for c, _, _ in complete}
    f = {(c['t_num'], c['t_den']) for c, _, _ in complete}
    # Trois fractions distinctes ; éviter de valider par des doublons ou uniquement une pose temporelle.
    return TARGET in p and len(p) >= 3 and len(f) >= 3


def argv(args, mode, where, threshold, count):
    sources = mode == 'sources'
    old = REFERENCE / ('source-span-endpoints-20261128' if sources else 'fraction-1266-20261128')
    old_mode = 'off' if sources else mode
    config = where / 'reglages';config.mkdir()
    shutil.copy2(old / f'reglages-{old_mode}' / 'play.toml', config / 'play.toml')
    (config / 'settings.toml').write_text(SETTINGS)
    recipe_file = config / 'play.toml';recipe = tomllib.loads(recipe_file.read_text())
    if recipe['image']['temporal_fix'] != 'off' or recipe['grade']['enabled']:
        raise RuntimeError('recette SDR/Tfix de référence altérée')
    if args.hdr_grade_order:
        # Cette expérience est distincte du défaut SDR : forcer le même ordre warp après SPAN dans
        # les DEUX passages HDR et garder le grade utilisateur réellement actif dans les deux.
        text,n=re.subn(r'(?m)^enabled = false$', 'enabled = true',recipe_file.read_text())
        text,m=re.subn(r'(?m)^span_order = .*$', "span_order = 'after'",text)
        if n!=1 or m!=1:raise RuntimeError('clé grade ou ordre SPAN de référence ambiguë')
        effective=tomllib.loads(text)
        if not effective['grade']['enabled'] or effective['interpolation']['span_order']!='after' or effective['hdr']['output']!='on':
            raise RuntimeError('recette HDR avec grade actif non attestée')
        recipe_file.write_text(text)
    template = json.loads((old / f'{old_mode}.command.json').read_text())
    cmd = [str(args.kirari.resolve()), 'play', str(args.source.resolve())]
    cmd += [arg for arg in template[3:] if not arg.startswith(('--data-dir=', '--snapshot'))]
    suffix='.pq.ppm' if args.hdr_grade_order else '.ppm'
    if args.hdr_grade_order:
        cmd.remove('--sdr');cmd.append('--trace-scene-layers')
        if args.hdr_grade_order=='screen':cmd.append('--grade-at-screen')
    cmd += [f'--data-dir={config}', f'--snapshot={where / (mode + suffix)}',
            f'--snapshot-media-at={Decimal(threshold) / 1_000_000:.6f}', f'--snapshot-frames={count}',
            '--snapshot-video-only']
    if not sources:cmd += ['--snapshot-interpolated']
    assert ('--scene-parallax' in cmd) == (mode == 'on')
    assert ('--rife=0' in cmd) == sources
    return cmd


def capture(args, mode, group, threshold, count, destination):
    from lecture import player_environment, run
    where = destination / group;where.mkdir()
    cmd = argv(args, mode, where, threshold, count)
    dump(where / 'command.json', cmd)
    if args.dry_run:return []
    env = player_environment(args.profile_from.resolve());env['SDL_VIDEODRIVER'] = 'wayland'
    log = where / 'lecture.log'
    print(f'{mode} · seuil {threshold} us · {count} instantanés', flush=True)
    run(cmd, log, args.timeout, env)
    body = log.read_text()
    if VIDEO_ONLY not in body:
        raise RuntimeError(f'{log}: pas de confirmation du mode vidéo seule (binaire reconstruit ?)')
    if not re.search(r'\[app\] \[info\] backend cuda \(', body) or 'SPAN FP16 natif chargé : 1920×1080' not in body:
        raise RuntimeError(f'{log}: CUDA/SPAN FP16 natif non attesté')
    if mode != 'sources' and 'RIFE fusionné : six moteurs et noyaux de colle, flot et masque' not in body:
        raise RuntimeError(f'{log}: RIFE fusionné non attesté')
    scopes={}
    if args.hdr_grade_order:
        if 'HDR10 output (PQ BT.2020) · HDR · grade' not in body or 'trace calques : activée' not in body:
            raise RuntimeError(f'{log}: HDR/grade/trace non attestés')
        source_grade=bool(re.search(r'grade avant le warp : [1-9]\d* images sources gradées',body))
        if args.hdr_grade_order=='screen':
            if GRADE_SCREEN not in body or source_grade:raise RuntimeError(f'{log}: double grade ou écran non attesté')
        elif GRADE_SCREEN in body or (mode!='sources' and not source_grade):
            raise RuntimeError(f'{log}: grade source de référence non attesté')
        scopes=dict(re.findall(r'instantané (\S+\.pq\.ppm) \([^\n]+?\) : masque des effets \(([^\n]+?)\)',body))
    captures = []
    for filename, p, a, b, n, d in PATTERN.findall(body):
        file = where / filename
        if not file.is_file():raise RuntimeError(f'capture absente : {file}')
        c = dict(file=str(file.relative_to(destination)), pts_us=int(p), left=int(a), right=int(b),
                 t_num=int(n), t_den=int(d))
        if args.hdr_grade_order:
            c['effect_where']=scopes.get(filename)
            expected='écran' if args.hdr_grade_order=='screen' else 'grade avant le warp'
            c['grade_route_valid']=mode=='sources' or c['effect_where']==expected
        if mode == 'sources' and (a != b or n != '0' or d != '1'):
            raise RuntimeError(f'vraie source incohérente : {c}')
        captures.append(c)
    if not captures:raise RuntimeError(f'{log}: aucun PTS de capture')
    return captures


def manifest(out, all_captures, pts, grade_order=None):
    off,on,sources = [all_captures[m] for m in ('off','on','sources')]
    complete, available, missing = usable_pairs(off,on,sources,pts)
    matches = [{'pts_us':a['pts_us'], 'left':a['left'], 'right':a['right'],
                't_num':a['t_num'], 't_den':a['t_den'], 'sources_us':list(end)} for a,_,end in complete]
    # Exposer uniquement les paires exactes (évite d'écraser une identité via collision de PTS).
    dump(out/'interpolations'/'appariements.json',
         {'captures':{'off':[a for a,_,_ in complete], 'on':[b for _,b,_ in complete]},
          'matches':matches,'video_only_confirmed':bool(complete),'grade_order':grade_order})
    dump(out/'sources'/'appariements.json',
         {'captures':{'off':[available[t] for t in sorted(available)]},'video_only_confirmed':bool(available),'grade_order':grade_order})
    dump(out/'toutes-captures.json', all_captures)
    result = {'pass':gate(complete),'matches':matches,'missing_sources_us':missing,'grade_order':grade_order,
              'required_pts_us':TARGET,'required_source_pts_us':list(TARGET_ENDPOINTS)}
    dump(out/'qualification.json', result)
    return result


class Checks(unittest.TestCase):
    def test_exact_pair_and_sources(self):
        def c(p,a,b,n,d):return dict(pts_us=p,left=a,right=b,t_num=n,t_den=d)
        p=TARGET;end=TARGET_ENDPOINTS;pts=[(end[0],37),(end[1],38)]
        off=[c(p,21,22,5,7)];on=[c(p,21,22,5,7)]
        ss=[c(end[0],21,21,0,1),c(end[1],22,22,0,1)]
        self.assertEqual(len(usable_pairs(off,on,ss,pts)[0]),1)
        self.assertFalse(usable_pairs(off,[c(p,20,21,5,7)],ss,pts)[0])
        self.assertEqual(usable_pairs(off,on,ss[:1],pts)[2],[end[1]])
        self.assertFalse(usable_pairs(off,on,ss,[(end[0],37),(end[1],39)])[0])
        self.assertFalse(usable_pairs([dict(off[0],grade_route_valid=False)],on,ss,pts)[0])
        self.assertFalse(usable_pairs(off,[dict(on[0],grade_route_valid=False)],ss,pts)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--profile-from', type=Path)
    parser.add_argument('--source', type=Path, default=Path('/tmp/nia-clean-20261128/nia7-video-only.mkv'))
    parser.add_argument('--kirari', type=Path, default=ROOT/'build/chantier-nvidia/release-nvidia/src/app/kirari')
    parser.add_argument('--max-rounds', type=int, choices=range(1,len(THRESHOLDS)+1),default=len(THRESHOLDS))
    parser.add_argument('--hdr-grade-order', choices=('prewarp','screen'), help='variante HDR distincte, grade actif dans les deux essais')
    parser.add_argument('--timeout',type=int,default=120)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--test',action='store_true')
    args=parser.parse_args()
    if args.test:return 0 if unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks)).wasSuccessful() else 1
    if args.out is None or args.profile_from is None or not (args.profile_from/'profil').is_dir():
        parser.error('sortie neuve et profil chaud existant obligatoires')
    if not args.source.is_file() or not args.kirari.is_file():parser.error('source remux ou lecteur absent')
    # lecture.run surveille les blocages de présentation et ne lance jamais deux processus en parallèle.
    sys.path.insert(0,str(ROOT/'tools/bench/zml'))
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    inter=out/'interpolations';inter.mkdir();sources=out/'sources';sources.mkdir()
    pts=source_pts();all_captures={m:[] for m in ('off','on','sources')}
    if args.dry_run:
        for mode,where in (('off',inter),('on',inter),('sources',sources)):
            capture(args,mode,'01-'+mode,1266470000 if mode=='sources' else THRESHOLDS[0],16 if mode=='sources' else 12,where)
        return 0
    for rnd,threshold in enumerate(THRESHOLDS[:args.max_rounds],1):
        for mode in ('off','on'):
            all_captures[mode] += capture(args,mode,f'{rnd:02}-{mode}',threshold,12 if rnd==1 else 8,inter)
        _,available,missing=usable_pairs(all_captures['off'],all_captures['on'],all_captures['sources'],pts)
        # Capturer d'abord toutes les sources utiles (dont les deux endpoints fixes) ; en cas de
        # perte de présentation, repartir juste avant la première source toujours manquante.
        missing=sorted(set(missing)|{p for p in TARGET_ENDPOINTS if p not in available})
        if missing:
            all_captures['sources'] += capture(args,'sources',f'{rnd:02}-sources',max(1266470000,missing[0]-1000),min(20,len(missing)+6),sources)
        result=manifest(out,all_captures,pts,args.hdr_grade_order)
        if result['pass']:
            print(f"PASS · {len(result['matches'])} PTS communs, dont {TARGET} t5/7",flush=True);return 0
    print(f'REFUS : PTS/fractions/sources manquants, voir {out / "qualification.json"}',file=sys.stderr)
    return 2


if __name__=='__main__':raise SystemExit(main())
