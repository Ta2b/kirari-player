#!/usr/bin/env python3
"""Chronos SPAN isolés déjà qualifiés : ABBA/BAAB, profil par étapes distinct ; CPU preflight par défaut."""
import argparse
import csv
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from full_mix import HERE,ROOT,need,sha,dump,snapshot

FP16=HERE.parent/'fp16'; PERF=HERE/'perf-cpu'
FAMILIES={'vertical-wino':('gpu-real-20261130','direct',('vertical-n2','vertical-n4'),512),
          'gate-cat':('gpu-gate-real-20261130','split-gate',('gate-stock',),768)}


def preflight(family):
    source=json.loads((PERF/'plan.json').read_text());arm=next(a for a in source['arms'] if a['family']==family)
    for p,want in source['headers'].items():need(sha(p)==want,'header changé')
    d=FP16/family;need(sha(d/'probe')==arm['quality_binary_sha256'] and sha(d/'probe.cpp')==arm['quality_source_sha256'], 'probe qualité changé')
    need(sha(arm['binary'])==arm['binary_sha256'] and sha(PERF/(family+'.cpp'))==arm['source_sha256'],'probe timing changé')
    spv=json.loads((d/'shader-plan.json').read_text())['arms']
    for s in spv.values():need(sha(s['shader'])==s['sha256'],'shader changé')
    campaign=d/FAMILIES[family][0];quality=json.loads((campaign/'summary.json').read_text())
    need(quality['complete'] and not quality['timing'] and len(quality['records'])==6,'qualification réelle absente')
    actual={r['arm']:r for r in quality['records'] if r['shape']=='real' and r['kind']=='actual'}
    base=FAMILIES[family][1];candidates=FAMILIES[family][2]
    need(set(actual)=={base,*candidates} and all(r['complete'] for r in actual.values()),'bras réel non admis')
    if family=='gate-cat':need(actual['gate-stock']['split_exact'],'gate non exact')
    return {'probe':arm,'spv':spv,'quality_summary_sha256':sha(campaign/'summary.json'),
            'expected_output':{k:r['output_sha256'] for k,r in actual.items()},
            'fixture':json.loads((campaign/'real-actual/fixture.json').read_text())}


def stats(values):
    a=np.asarray(values,dtype=np.float64);need(a.size and np.isfinite(a).all() and a.min()>0,'timestamp invalide')
    return {'n':int(a.size),'p50_us':float(np.quantile(a,.5)),'p95_us':float(np.quantile(a,.95)),'p99_us':float(np.quantile(a,.99))}


def read_times(path,reps,profile,launches):
    rows=[];stages=[]
    for line in path.read_text().splitlines():
        t=line.split('\t')
        if t[0].startswith('gpu_us_'):rows.append((int(t[0].split('_')[-1]),float(t[1])))
        if t[0]=='stage_us':stages.append((int(t[1]),int(t[2]),int(t[3]),t[4],float(t[5])))
    need(len(rows)==2*reps and all(sum(p==i for p,_ in rows)==reps for i in (1,2)),'nombre de timestamps')
    need(len(stages)==(2*reps*launches if profile else 0),'nombre de timestamps étapes')
    if profile:
        for p in (1,2):
            for i in range(reps):
                s=[x for x in stages if x[:2]==(p,i)];need([x[2] for x in s]==list(range(launches)),'ordre étapes')
                total=rows[(p-1)*reps+i][1];need(abs(sum(x[4] for x in s)-total)<=max(.05,.0001*total),'timestamps étapes non additifs')
    return rows,stages


def campaign(family,pre,out):
    d=FP16/family;base,candidates,quota=FAMILIES[family][1:]
    need(not out.exists() and out.parent.resolve()==HERE,'sortie neuve locale')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for l in (l1,l2):fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # test d'allocation réel, immédiatement libéré; aucun dispatch sur quota insuffisant.
        with tempfile.TemporaryFile(prefix='kirari-span-perf-quota.',dir='/dev/shm') as f:os.posix_fallocate(f.fileno(),0,quota*1024*1024)
        scratch=Path(tempfile.mkdtemp(prefix='kirari-span-perf.',dir='/dev/shm'));out.mkdir();dump(out/'scratch.json',{'path':str(scratch),'reserved_mib':quota})
        snapshot(out/'gpu-before.csv');records=[];report={'family':family,'complete':False,'records':records,'quality_summary_sha256':pre['quality_summary_sha256']}
        try:
            spec=importlib.util.spec_from_file_location('span_oracle',d/'oracle.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
            folder=scratch/'fixture';m=mod.fixture(folder,960,540,'actual');need(m['sha256']==pre['fixture']['sha256'],'fixture réelle différente de qualité')
            dump(out/'fixture.json',m)
            env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','VK_DRIVER_FILES':'/usr/share/vulkan/icd.d/nvidia_icd.json',
                 'XDG_CACHE_HOME':str(scratch/'xdg-cache'),'__GL_SHADER_DISK_CACHE_PATH':str(scratch/'nv-cache'),'OPENBLAS_NUM_THREADS':'1'}
            def arm(name,pair,cycle,mode,reps):
                rec=out/f'{len(records):02d}-{pair}-{cycle}-{name}-{mode}';rec.mkdir();raw=scratch/'one-output.f16'
                shader=pre['spv']['glsl-halo-stock-real' if name=='direct' else name]['shader'] if family=='vertical-wino' else str(d)
                cmd=[pre['probe']['binary'],name,shader,str(folder),str(raw),'960','540','actual',mode,str(reps)]
                dump(rec/'command.json',cmd);snapshot(rec/'gpu-before.csv');row={'pair':pair,'cycle':cycle,'arm':name,'mode':mode,'complete':False}
                try:
                    with (rec/'run.log').open('x') as f:run=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=90)
                    row['exitcode']=run.returncode;need(run.returncode==0 and raw.is_file(),'run refusé')
                    row['output_sha256']=sha(raw);need(row['output_sha256']==pre['expected_output'][name],'sortie répétée différente de qualité')
                    launches=2 if name=='split-gate' else 1
                    times,stages=read_times(rec/'run.log',reps,mode=='stages',launches)
                    row['whole_us']=times;row['summary']=stats([v for _,v in times]);row['stage_us']=stages
                    if stages:
                        # Timeline relative mesurée du dispatch, pas un temps absolu ni une trace système.
                        t=[]
                        for p in (1,2):
                            for i in range(reps):
                                cursor=0.
                                for a in [x for x in stages if x[:2]==(p,i)]:
                                    t.append({'pass':p,'iteration':i,'stage':a[3],'start_us':cursor,'end_us':cursor+a[4]});cursor+=a[4]
                        dump(rec/'relative-gpu-timeline.json',t)
                    row['complete']=True;raw.unlink()
                finally:
                    snapshot(rec/'gpu-after.csv');records.append(row);dump(rec/'result.json',row);dump(out/'summary.json',report)
            # Pas de profileur externe dans les séries ABBA. 2 passes × 12 dispatchs mesurés par process,
            # chacune précédée de 4 warmups et insertion de timestamps bornant le bloc entier.
            for candidate in candidates:
                for cycle,order in (('ABBA',(base,candidate,candidate,base)),('BAAB',(candidate,base,base,candidate))):
                    for name in order:arm(name,candidate,cycle,'whole',12)
            # Profil chronologique par étapes séparé, jamais agrégé avec les mesures whole.
            for name in (base,*candidates):arm(name,'profile','stages','stages',5)
            compares={}
            for candidate in candidates:
                by_cycle={}
                for cycle in ('ABBA','BAAB'):
                    sel=[r for r in records if r['mode']=='whole' and r['pair']==candidate and r['cycle']==cycle]
                    by_cycle[cycle]={n:stats([v for r in sel if r['arm']==n for _,v in r['whole_us']]) for n in (base,candidate)}
                allstats={n:stats([v for r in records if r['mode']=='whole' and r['pair']==candidate and r['arm']==n for _,v in r['whole_us']]) for n in (base,candidate)}
                gain=[1-v[candidate]['p50_us']/v[base]['p50_us'] for v in by_cycle.values()]
                compares[candidate]={'by_cycle':by_cycle,'aggregate':allstats,'p50_gain_each_cycle':gain,
                  'micro_candidate_only':all(g>=.05 for g in gain) and allstats[candidate]['p95_us']<=1.02*allstats[base]['p95_us'],
                  'desktop_guard_requires_review':True}
            report['comparisons']=compares;report['complete']=True;dump(out/'summary.json',report)
            shutil.rmtree(scratch)  # uniquement répertoire propre après toutes preuves vertes
            print(f'{family} ABBA+BAAB et profil PASS',flush=True)
        finally:snapshot(out/'gpu-after.csv')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--family',choices=tuple(FAMILIES));p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    need(not a.local_authorized or a.family and a.out,'réservation + famille + sortie requises')
    for name in ((a.family,) if a.family else FAMILIES):
        pre=preflight(name);print(name,'CPU preflight PASS',flush=True)
        if a.local_authorized:campaign(name,pre,a.out.resolve())


if __name__=='__main__':main()
