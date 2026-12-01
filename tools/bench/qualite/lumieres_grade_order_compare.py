#!/usr/bin/env python3
"""Comparer grade avant warp / écran seul, mêmes captures et traces vidéo HDR.

Les écarts de grade sont attendus (ordre différent) : on n'applique pas la
porte d'extinction à la différence inter-ordre. Les portes guide+contrôle
demeurent évaluées séparément dans chacun des deux rapports d'origine.
"""
import argparse
import json
from pathlib import Path
import tomllib
import unittest

import numpy as np
from lumieres_gpu import compare, delta_e, read_ppm16
from lumieres_layer_trace_compare import compare_logs
from lumieres_prewarp_probe import validate_log


def normalized_command(command, screen):
    if command.count('--grade-at-screen') != int(screen):
        raise ValueError('bascule grade à l’écran non unique ou dans le mauvais passage')
    if not {'--trace-scene-layers', '--snapshot-video-only', '--rife=2', '--scene-map'} <= set(command):
        raise ValueError('capture HDR RIFE ×2 et trace exactes requises')
    return [x for x in command if x != '--grade-at-screen' and not x.startswith(('--data-dir=', '--snapshot='))]


def normalized_settings(path):
    values = tomllib.loads(path.read_text())
    # Seul le chemin du dossier de moteurs isolé varie d'un passage à l'autre.
    for section in values.values():
        if isinstance(section, dict):section.pop('install_dir', None)
    values.pop('install_dir', None)
    return values


def capture_key(row):
    return (row['pts_us'], row['t_num'], row['t_den'])


def identity(row):
    if row['t_num'] == 0 and row['t_den'] == 1:
        if row['left'] != row['right']:raise ValueError(f'source invalide : {row}')
        return (row['left'], row['right'], row['pts_us'], row['pts_us'])
    if not 0 < row['t_num'] < row['t_den'] or row['left'] == row['right']:
        raise ValueError(f'instant invalide : {row}')
    return (row['left'], row['right'], row['source_left_pts_us'], row['source_right_pts_us'])


def exact_pairs(left, right):
    def unique(rows):
        if isinstance(rows, dict):rows = list(rows.values())
        by_key = {capture_key(row): row for row in rows}
        if len(by_key) != len(rows):raise ValueError('capture PTS/fraction dupliquée')
        return by_key
    a, b = unique(left), unique(right)
    paired = []
    for key in sorted(a.keys() & b.keys()):
        if identity(a[key]) != identity(b[key]):raise ValueError(f'identité source divergente au même instant : {key}')
        paired.append((a[key], b[key]))
    return paired


def trace_for_capture(trace, row):
    a_id, b_id, a_pts, b_pts = identity(row)
    if a_pts == b_pts:
        # Une source vraie lit le grade et la plaque propres à B, pas un instant de la paire.
        rows = [r for r in trace['pairs'] if r['key'][3] == b_pts]
    else:
        rows = [r for r in trace['pairs'] if r['key'][1] == a_pts and r['key'][3] == b_pts]
    if len(rows) != 1 or rows[0]['base'] is None or rows[0]['guided'] is None:
        return {'known': False, 'reason': 'trace paire absente ou ambiguë'}
    entry = rows[0]
    for log in (entry['base'], entry['guided']):
        if log['right']['id'] != b_id or (a_pts != b_pts and log['left']['id'] != a_id):
            return {'known': False, 'reason': 'identité de trace incohérente avec capture'}
    return {'known': True, 'key': entry['key'], 'exact_equal': not entry['exact'],
            'material_equal': not entry['material'], 'exact_diff': entry['exact'], 'material_diff': entry['material']}


def compare_runs(prewarp, screen):
    rp, rs = [json.loads((d/'rapport.json').read_text()) for d in (prewarp, screen)]
    if rp.get('grade_route') != 'prewarp' or rs.get('grade_route') != 'screen' or rp['mode'] != rs['mode']:
        raise ValueError('rapports de grade/recette incorrects')
    tags = set(rp['captures'])
    if tags != set(rs['captures']):raise ValueError('témoins guide/contrôle non identiques')
    result = {'mode':rp['mode'], 'gate_prewarp':rp['gate'], 'gate_screen':rs['gate'], 'runs':{}}
    for tag in sorted(tags):
        args_p, args_s = [json.loads((d/f'{tag}.command.json').read_text()) for d in (prewarp,screen)]
        if normalized_command(args_p,False) != normalized_command(args_s,True):
            raise ValueError(f'{tag}: seuls grade et dossier de capture peuvent différer')
        for filename in ('play.toml','settings.toml'):
            p,s = [normalized_settings(d/f'reglages-{tag}'/filename) for d in (prewarp,screen)]
            if p != s:raise ValueError(f'{tag}: {filename} non identique')
        log_p, log_s = [d/f'{tag}.log' for d in (prewarp,screen)]
        validate_log(log_p.read_text(),rp['mode']=='guide-only',False)
        validate_log(log_s.read_text(),rs['mode']=='guide-only',True)
        trace = compare_logs(log_p,log_s,1920,1080)
        fixture = json.loads((Path(args_p[2]).parent/'manifest.json').read_text())
        rows=[]
        for a,b in exact_pairs(rp['captures'][tag],rs['captures'][tag]):
            # Les captures source viennent du même index, les synthèses du même t/num/den.
            index = a['source_index'] if 'source_index' in a else a['center_index']
            other_index = b['source_index'] if 'source_index' in b else b['center_index']
            if index != other_index:raise ValueError('index source différent malgré identité PTS')
            rows.append({'pts_us':a['pts_us'],'fraction':[a['t_num'],a['t_den']],
                         'sources':list(identity(a)),'prewarp_file':a['file'],'screen_file':b['file'],
                         'trace':trace_for_capture(trace,a),
                         **compare(prewarp/a['file'],screen/b['file'],index,fixture)})
        result['runs'][tag]={'matches':len(rows),'trace_exact_at_matches':sum(row['trace'].get('exact_equal',False) for row in rows),
                             'trace_material_at_matches':sum(row['trace'].get('material_equal',False) for row in rows),
                             'trace_unknown_at_matches':sum(not row['trace']['known'] for row in rows),
                             'first_material_difference':trace['first_material_difference'],
                             'trace':trace,'captures':rows}
    return result


NIA_TARGET = 1266587000


def nia_captures(directory, mode, route):
    data=json.loads((directory/'interpolations'/'appariements.json').read_text())
    if data.get('grade_order')!=route or not data.get('video_only_confirmed'):
        raise ValueError(f'{directory}: manifeste Nia HDR propre non attesté')
    matches={capture_key(m):m for m in data['matches']}
    rows=[]
    for row in data['captures'][mode]:
        match=matches[capture_key(row)]
        if any(row[k]!=match[k] for k in ('left','right')) or not row.get('grade_route_valid'):
            raise ValueError('capture Nia hors route grade/identité annoncée')
        a,b=match['sources_us'];rows.append({**row,'source_left_pts_us':a,'source_right_pts_us':b})
    return rows


def nia_recipe(command, route, mode, keep_schedule=False):
    if command.count('--grade-at-screen')!=int(route=='screen') or ('--scene-parallax' in command)!=(mode=='on'):
        raise ValueError('bascule incorrecte grade/parallaxe')
    if not {'--trace-scene-layers','--snapshot-video-only','--rife=7'} <= set(command) or '--sdr' in command:
        raise ValueError('recette Nia HDR ×7 non attestée')
    ignored=('--data-dir=','--snapshot=') if keep_schedule else ('--data-dir=','--snapshot=','--snapshot-media-at=','--snapshot-frames=')
    return [v for v in command if v!='--grade-at-screen' and not v.startswith(ignored)]


def nia_pixels(a,b):
    first,second=read_ppm16(a),read_ppm16(b)
    if first.shape != second.shape:raise ValueError('capture Nia de forme différente')
    h,w=first.shape[:2];de=delta_e(first,second)
    # ROI écran fixées dans le chantier grille : même repère normalisé pour les deux routes.
    boxes={'grille_loin':(120,1140,420,1340),'pres_acteur_gauche':(853,1067,1107,1360),
           'grille_droite':(1707,1067,1920,1360),'coeur_acteur':(1000,200,1400,1100)}
    def stats(values):
        return {'mean':float(values.mean()),'p95':float(np.percentile(values,95)),
                'p99.9':float(np.percentile(values,99.9)),'max':float(values.max()),'share_over_1':float((values>1.).mean())}
    return {'screen':stats(de),**{k:stats(de[y0*h//1440:y1*h//1440,x0*w//2560:x1*w//2560])
                                   for k,(x0,y0,x1,y1) in boxes.items()}}


def compare_nia(prewarp,screen):
    result={'fixture':'Nia E7 grille, HDR','required_pts_us':NIA_TARGET,'modes':{}}
    traces={}
    for mode in ('off','on'):
        rows=[]
        for a,b in exact_pairs(nia_captures(prewarp,mode,'prewarp'),nia_captures(screen,mode,'screen')):
            da,db=[d/'interpolations'/Path(row['file']).parent for d,row in ((prewarp,a),(screen,b))]
            args_a,args_b=[json.loads((d/'command.json').read_text()) for d in (da,db)]
            if nia_recipe(args_a,'prewarp',mode)!=nia_recipe(args_b,'screen',mode):raise ValueError('recette Nia divergente')
            for name in ('play.toml','settings.toml'):
                if normalized_settings(da/'reglages'/name)!=normalized_settings(db/'reglages'/name):
                    raise ValueError(f'Nia {name} différent entre les deux ordres')
            schedule=nia_recipe(args_a,'prewarp',mode,True)==nia_recipe(args_b,'screen',mode,True)
            pair_logs=(da/'lecture.log',db/'lecture.log')
            if pair_logs not in traces:traces[pair_logs]=compare_logs(*pair_logs,1920,1080)
            rows.append({'pts_us':a['pts_us'],'fraction':[a['t_num'],a['t_den']],'sources':list(identity(a)),
                         'prewarp_file':a['file'],'screen_file':b['file'],'same_capture_schedule':schedule,
                         'trace':trace_for_capture(traces[pair_logs],a),
                         'delta_itp':nia_pixels(prewarp/'interpolations'/a['file'],screen/'interpolations'/b['file'])})
        at_target=next((row for row in rows if row['pts_us']==NIA_TARGET and row['fraction']==[5,7]),None)
        result['modes'][mode]={'captures':rows,'matches':len(rows),'target_present':at_target is not None,
                              'target_trace_exact':bool(at_target and at_target['trace'].get('exact_equal')),
                              'trace_exact_at_matches':sum(r['trace'].get('exact_equal',False) for r in rows),
                              'trace_material_at_matches':sum(r['trace'].get('material_equal',False) for r in rows)}
    result['interpretable']=all(v['matches']>=3 and v['target_trace_exact'] for v in result['modes'].values())
    return result


class Checks(unittest.TestCase):
    def test_same_pts_is_not_enough_without_same_pair(self):
        a={'pts_us':1500,'left':1,'right':2,'t_num':1,'t_den':2,'source_left_pts_us':1000,'source_right_pts_us':2000}
        self.assertEqual(len(exact_pairs([a],[dict(a)])),1)
        self.assertFalse(exact_pairs([a],[dict(a,pts_us=1501)]))
        with self.assertRaises(ValueError):exact_pairs([a],[dict(a,right=3)])
        with self.assertRaises(ValueError):exact_pairs([a],[dict(a,source_right_pts_us=2010)])
        with self.assertRaises(ValueError):exact_pairs([a,a],[a])

    def test_grade_scope_log_cannot_mix_routes(self):
        from lumieres_prewarp_probe import GRADE_SCREEN_MARKER
        baseline='\n'.join(['instantané vidéo seule : sans interface ni incrustations','HDR10 output (PQ BT.2020) · HDR · grade',
                           'SPAN FP16 natif chargé','RIFE ×2 :','carte de la scène : 4 paires lancées'])
        source=baseline+'\ngrade avant le warp : 5 images sources gradées'
        screen=baseline+'\n'+GRADE_SCREEN_MARKER
        self.assertEqual(validate_log(source,True)['grade_route'],'prewarp')
        self.assertEqual(validate_log(screen,True,True)['grade_route'],'screen')
        for bad in (source,baseline,source+'\n'+GRADE_SCREEN_MARKER):
            with self.assertRaises(ValueError):validate_log(bad,True,True)
        with self.assertRaises(ValueError):validate_log(screen,True,False)

    def test_unknown_trace_is_not_equivalence(self):
        a={'pts_us':1500,'left':1,'right':2,'t_num':1,'t_den':2,'source_left_pts_us':1000,'source_right_pts_us':2000}
        self.assertFalse(trace_for_capture({'pairs':[]},a)['known'])
        row={'key':[1,1000,1,2000],'base':{'left':{'id':1},'right':{'id':2}},'guided':{'left':{'id':1},'right':{'id':2}},
             'exact':['affine-carte'],'material':[]}
        evidence=trace_for_capture({'pairs':[row]},a);self.assertTrue(evidence['known']);self.assertFalse(evidence['exact_equal']);self.assertTrue(evidence['material_equal'])

    def test_nia_schedule_may_differ_but_not_recipe_or_parallax(self):
        a=['kirari','play','nia.mkv','--trace-scene-layers','--snapshot-video-only','--rife=7','--scene-parallax','--snapshot-media-at=1266.5']
        b=a[:-1]+['--grade-at-screen','--snapshot-media-at=1266.586']
        self.assertEqual(nia_recipe(a,'prewarp','on'),nia_recipe(b,'screen','on'))
        self.assertNotEqual(nia_recipe(a,'prewarp','on',True),nia_recipe(b,'screen','on',True))
        with self.assertRaises(ValueError):nia_recipe(b,'screen','off')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prewarp',type=Path);p.add_argument('--screen',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--nia',action='store_true',help='manifeste HDR Nia : comparer le même mode parallaxe entre les ordres')
    p.add_argument('--test',action='store_true')
    args=p.parse_args()
    if args.test:raise SystemExit(int(not unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks)).wasSuccessful()))
    if not all((args.prewarp,args.screen,args.out)):p.error('deux dossiers et sortie obligatoires')
    result=compare_nia(args.prewarp,args.screen) if args.nia else compare_runs(args.prewarp,args.screen)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    if args.nia:
        print({mode:{k:v for k,v in entry.items() if k!='captures'} for mode,entry in result['modes'].items()})
        raise SystemExit(int(not result['interpretable']))
    print({tag:{k:v for k,v in run.items() if k not in ('trace','captures')} for tag,run in result['runs'].items()})
    # Un écart d'ordre n'est interprétable que s'il y a des PTS communs et une trace comparable.
    raise SystemExit(int(any(run['matches']==0 or run['trace_exact_at_matches']==0 for run in result['runs'].values())))
