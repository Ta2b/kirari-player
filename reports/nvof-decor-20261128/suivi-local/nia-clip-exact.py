"""Porte de montage continu : un programme d'instants indépendant et les captures réelles.

Ce script ne capture pas le lecteur. Il refuse un montage qui perd un instant,
remplace une source, duplique une frame ou confond deux PTS/fractions. Les
ffconcat sont des plans de vidéo ; leurs horloges encodées restent à vérifier.
"""
import argparse
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import re
import unittest


def records(path):
    text=path.read_text();return json.loads(text) if text.lstrip().startswith('[') else [json.loads(v) for v in text.splitlines() if v.strip()]


def key(row):
    p,a,b,n,d=[int(row[v]) for v in ('pts_us','left_pts_us','right_pts_us','t_num','t_den')]
    li,ri,epoch=[int(row[v]) for v in ('left_id','right_id','epoch')]
    if (n,d)==(0,1):
        if not p==a==b or li!=ri:raise ValueError(f'source incohérente : {row}')
    else:
        if not 0<n<d or not a<p<b or li==ri or abs(Fraction(a*d+(b-a)*n,d)-p)>1:
            raise ValueError(f'instant incohérent : {row}')
    return epoch,p,a,b,li,ri,n,d


def unique(rows):
    out={}
    for row in rows:
        k=key(row)
        if k in out:raise ValueError(f'instant dupliqué : {k}')
        out[k]=row
    if len({k[1] for k in out})!=len(out):raise ValueError('plusieurs identités à un PTS')
    return out


def align(schedule,variants):
    if len(variants)<2:raise ValueError('deux variantes au minimum')
    required=unique(schedule);keys=list(required)
    if not keys or any(keys[i][1]>=keys[i+1][1] for i in range(len(keys)-1)):
        raise ValueError('programme de PTS non ordonné ou vide')
    actual={k:unique(v) for k,v in variants.items()}
    missing={name:[k for k in keys if k not in frames] for name,frames in actual.items()}
    # Une capture d'un même PTS avec une autre fraction/paire est un défaut distinct d'une perte.
    by_pts={k[1]:k for k in keys}
    mismatched={name:[k for k in frames if k[1] in by_pts and k!=by_pts[k[1]]] for name,frames in actual.items()}
    result={'expected':len(keys),'complete':all(not v for v in missing.values()) and all(not v for v in mismatched.values()),
            'missing':missing,'mismatched':mismatched,'matches':[]}
    if result['complete']:
        result['matches']=[{'key':list(k),'files':{name:frames[k]['file'] for name,frames in actual.items()}} for k in keys]
    return result


def check_fixed_grid(schedule,source_pts,factor):
    """Le programme ne peut pas lui-même esquiver une série d'instants manquants."""
    if factor<2:raise ValueError('cadence fixe multipliée requise')
    rows=list(unique(schedule));sources=[k[1] for k in rows if k[-2:]==(0,1)]
    if len(sources)<2 or rows[0][-2:]!=(0,1) or rows[-1][-2:]!=(0,1):raise ValueError('clip borné par deux vraies sources requis')
    expected=[v for v in source_pts if sources[0]<=v<=sources[-1]]
    if sources!=expected:raise ValueError('source réelle absente du programme')
    identity={k[1]:(k[0],k[4]) for k in rows if k[-2:]==(0,1)}
    for k in rows:
        if k[-2:]!=(0,1) and (identity.get(k[2])!=(k[0],k[4]) or identity.get(k[3])!=(k[0],k[5])):
            raise ValueError('une synthèse ne désigne pas les deux vraies sources du programme')
    pairs={(k[2],k[3],Fraction(k[-2],k[-1])) for k in rows if k[-2:]!=(0,1)}
    all_pairs={(a,b,Fraction(i,factor)) for a,b in zip(sources,sources[1:]) for i in range(1,factor)}
    if pairs!=all_pairs or len(rows)!=len(sources)+len(all_pairs):raise ValueError('programme de cadence fixe incomplet')


def ffconcat_quote(path):return "'"+str(path).replace("'","'\\''")+"'"


def write_plan(out,aligned,manifests):
    out.mkdir(parents=True,exist_ok=False)
    if aligned['complete']:
        absent=[]
        for row in aligned['matches']:
            for name,manifest in manifests.items():
                path=Path(row['files'][name]);path=path if path.is_absolute() else manifest.parent/path
                if not path.is_file():absent.append(str(path))
        if absent:aligned['complete']=False;aligned['missing_files']=absent
    (out/'appariements.json').write_text(json.dumps(aligned,indent=2)+'\n')
    if not aligned['complete']:return
    rows=aligned['matches'];times=[r['key'][1] for r in rows]
    if len(times)<2:raise ValueError('pas de durée de lecture continue')
    durations=[(b-a)/1e6 for a,b in zip(times,times[1:])];durations.append(durations[-1])
    for name,manifest in manifests.items():
        # Durées entre PTS exacts de la source, aucune cadence inventée ni comblement de trou.
        lines=['ffconcat version 1.0']
        for row,dt in zip(rows,durations):
            path=Path(row['files'][name]);path=path if path.is_absolute() else manifest.parent/path
            if not path.is_file():raise ValueError(f'capture absente sur disque : {path}')
            lines.extend([f'file {ffconcat_quote(path)}','option framerate 1000000',f'duration {dt:.6f}'])
        # Le dernier instant supplémentaire du concat demuxer est un marque-durée, pas une vraie image
        # du lecteur. Encoder exactement len(rows) images et vérifier PTS/compte ensuite.
        last=Path(rows[-1]['files'][name]);last=last if last.is_absolute() else manifest.parent/last
        lines.extend([f'file {ffconcat_quote(last)}','option framerate 1000000'])
        (out/f'{name}.ffconcat').write_text('\n'.join(lines)+'\n')


class Checks(unittest.TestCase):
    def test_missing_or_wrong_identity_cannot_make_continuous_clip(self):
        a=dict(epoch=1,pts_us=1000,left_pts_us=1000,right_pts_us=1000,t_num=0,t_den=1,left_id=1,right_id=1,file='a.ppm')
        b=dict(epoch=1,pts_us=1200,left_pts_us=1000,right_pts_us=1400,t_num=1,t_den=2,left_id=1,right_id=2,file='b.ppm')
        self.assertTrue(align([a,b],{'off':[a,b],'on':[a,b]})['complete'])
        self.assertFalse(align([a,b],{'off':[a,b],'on':[a]})['complete'])
        wrong=dict(b,right_id=3)
        self.assertFalse(align([a,b],{'off':[a,b],'on':[a,wrong]})['complete'])
        with self.assertRaises(ValueError):align([a,b],{'off':[a,b,b],'on':[a,b]})

    def test_fixed_program_cannot_omit_sources_or_fraction(self):
        a=dict(epoch=1,pts_us=1000,left_pts_us=1000,right_pts_us=1000,t_num=0,t_den=1,left_id=1,right_id=1)
        b=dict(epoch=1,pts_us=1400,left_pts_us=1400,right_pts_us=1400,t_num=0,t_den=1,left_id=2,right_id=2)
        m=dict(epoch=1,pts_us=1200,left_pts_us=1000,right_pts_us=1400,t_num=1,t_den=2,left_id=1,right_id=2)
        check_fixed_grid([a,m,b],[1000,1400],2)
        with self.assertRaises(ValueError):check_fixed_grid([a,b],[1000,1400],2)
        with self.assertRaises(ValueError):check_fixed_grid([a,m,b],[1000,1200,1400],2)
        with self.assertRaises(ValueError):check_fixed_grid([a,dict(m,right_id=7),b],[1000,1400],2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--schedule',type=Path);p.add_argument('--variant',action='append')
    p.add_argument('--out',type=Path);p.add_argument('--decode-log',type=Path);p.add_argument('--factor',type=int)
    p.add_argument('--test',action='store_true');args=p.parse_args()
    if args.test:raise SystemExit(int(not unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks)).wasSuccessful()))
    if not args.schedule or not args.variant or len(args.variant)<2 or not args.out or not args.decode_log or not args.factor:
        p.error('programme indépendant, décodage PTS, facteur fixe, ≥2 variantes et sortie neuve')
    manifests={}
    for item in args.variant:
        name,sep,value=item.partition('=')
        if not sep or not re.fullmatch(r'[a-zA-Z0-9_-]+',name) or name in manifests:p.error('variante nom=manifest unique')
        manifests[name]=Path(value).resolve()
    schedule=records(args.schedule)
    source_pts=[int(Decimal(v)*1_000_000) for v in re.findall(r'n:\s*\d+\s+pts:[^ ]+\s+pts_time:([0-9.]+)',args.decode_log.read_text())]
    check_fixed_grid(schedule,source_pts,args.factor)
    aligned=align(schedule,{name:records(path) for name,path in manifests.items()})
    write_plan(args.out,aligned,manifests);print('PASS' if aligned['complete'] else 'REFUS',aligned['expected'],'instants',flush=True)
    raise SystemExit(int(not aligned['complete']))
