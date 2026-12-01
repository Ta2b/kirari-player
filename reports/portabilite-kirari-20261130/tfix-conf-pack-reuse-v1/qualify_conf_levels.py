#!/usr/bin/env python3
"""Extend exact two-phase conf_pack qualification to fixed S2 and S3, no rebuild."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys

import prepare as p
import preflight as pre

sys.path.insert(0,str(p.HERE.parent/'rife-fused-diagnostic'))
import mixed_reader_qualify as common

HERE=p.HERE
OLD=p.PUB/'preflight-levels-perf.json'
CONF=HERE/'preflight-v1.json'
PRE=HERE/'preflight-conf-levels-v1.json'
WORK=p.DEST/'levels-fixed-v1'
LOCKS=(Path('/run/user/1000/kirari-banc-zml-1000.lock'),p.UP.parent/'rtx.lock')


def read(path):return json.loads(Path(path).read_text())
def check(ok,why):
    if not ok:raise RuntimeError(why)


def prepare():
    check(not PRE.exists() and not WORK.exists(),'fresh CPU preflight')
    old=read(OLD);conf=read(CONF)
    check(read(HERE/'quality013/result.json')['completed'] and read(HERE/'quality002/result.json')['completed'],'S1 qualification')
    runners={k:conf[k+'_runner'] for k in ('base','candidate')}
    for r in runners.values():check(p.sha(r['path'])==r['sha256'],'exact runner')
    WORK.mkdir();records={}
    for level in ('s2','s3'):
        v=old['variants'][level];proof=p.PUB/f'gpu-{level}-v1/summary.json';hist=read(proof)
        check(p.sha(proof)==v['quality_proof_sha256'] and hist['complete'],'historical quality')
        args=[a for m in v['contract']['manifests'] for a in (m['path'],m['sha256'])]
        check(all(p.sha(args[i])==args[i+1] for i in (0,2)),'manifest')
        fixtures={}
        for label,key in (('013','13'),('002','2')):
            w=v['contract']['windows'][key];h=hist['phases']['warm-first'+label]
            check(h['returncode']==0 and h['outputs']['rgb']['pass'] and h['artifacts']==hist['phases']['cold-first013']['artifacts'],'historical fixture')
            src=w['identity']['source_rgb'];check(src['path']==w['rgb'] and p.sha(src['path'])==src['sha256'],'input sha')
            fixtures[label]={'input':src,'expected_sha256':h['outputs']['rgb']['sha256'],'count':h['outputs']['rgb']['count']}
        caches={}
        for kind in ('base','candidate'):
            cache=WORK/level/kind;(cache/'vulkan').mkdir(parents=True)
            for name,r in v['plans'].items():
                check(p.sha(r['path'])==r['sha256'],'source plan');dest=cache/name;shutil.copy2(r['path'],dest);dest.chmod(0o400)
                check(p.sha(dest)==r['sha256'],'clone plan')
            caches[kind]={'path':str(cache),'inventory':pre.inventory(cache)}
        records[level]={'fixtures':fixtures,'manifests':args,'caches':caches,'historical_proof_sha256':p.sha(proof)}
    common.dump(PRE,{'scope':'private4 S2/S3 fixed, exact same five historical graph plans, conf shader only, no builder','gpu':False,'old_sha256':p.sha(OLD),'conf_sha256':p.sha(CONF),'runners':runners,'levels':records,
        'quality_schedule':[(l,'candidate',f) for l in ('s2','s3') for f in ('013','002')],
        'bench_schedule':[(l,k,'013') for l in ('s2','s3') for k in ('base','candidate','candidate','base')],
        'scratch_cap_bytes':100*1024**2})
    print('CPU S2/S3 exact preflight PASS')


def run(phase):
    r=read(PRE);check(p.sha(OLD)==r['old_sha256'] and p.sha(CONF)==r['conf_sha256'],'preflight receipts')
    q=HERE/'conf-levels-quality-v1';out=q if phase=='quality' else HERE/'conf-levels-bench-v1'
    check(not out.exists(),'no reroll')
    if phase=='bench':check(read(q/'summary.json')['complete'],'S2/S3 quality first')
    for kind,m in r['runners'].items():check(p.sha(m['path'])==m['sha256'],'runner changed')
    for l,v in r['levels'].items():
        for f in v['fixtures'].values():check(p.sha(f['input']['path'])==f['input']['sha256'],'input changed')
        for c in v['caches'].values():check(pre.inventory(Path(c['path']))==c['inventory'],'cache changed')
    env={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')}
    env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    schedule=r[phase+'_schedule'];rows=[]
    with LOCKS[0].open('rb') as a, LOCKS[1].open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();common.graphics_preflight(out)
        try:
            for i,(l,k,f) in enumerate(schedule):
                v=r['levels'][l];fi=v['fixtures'][f];c=v['caches'][k];folder=out/f'{i}-{l}-{k}-{f}';folder.mkdir()
                output=WORK/f'{phase}-{i}-{l}-{k}-{f}.f16';check(not output.exists(),'output')
                argv=[r['runners'][k]['path'],'run',c['path'],fi['input']['path'],str(output),*v['manifests'],'fixed',phase]
                common.dump(folder/'command.json',argv);common.snapshot(folder/'gpu-before.csv')
                with (folder/'run.log').open('wb') as log:code=subprocess.run(argv,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=90).returncode
                common.snapshot(folder/'gpu-after.csv');log=(folder/'run.log').read_text();row={'level':l,'variant':k,'fixture':f,'exit':code,'completed':False};rows.append(row)
                check(code==0 and 'construit en ' not in log and all(s in log for s in ('PASS refus avant GPU','PASS opt-in disabled','bord répété exact')),'load-only quality')
                check(pre.inventory(Path(c['path']))==c['inventory'],'cache changed')
                loaded=dict(re.findall(r'^LOADED_INPUT (\S+) ([a-f0-9]{64})$',log,re.M));check(loaded=={Path(n).name:x['sha256'] for n,x in c['inventory'].items()},'five loaded exact')
                digest=p.sha(output);check(output.stat().st_size==2*fi['count'] and digest==fi['expected_sha256'],'historical oracle exact')
                row.update(output_sha256=digest,output_bytes=output.stat().st_size,cache_unchanged=True)
                if phase=='bench':
                    times={}
                    for role,n,med,p95,total in re.findall(r'^GPU_TIME (\w+) (\d+) (\S+) (\S+) (\S+)$',log,re.M):times[role]={'n':int(n),'p50_ms':float(med),'p95_ms':float(p95),'total_ms':float(total)}
                    check(set(times)=={'encode','window_reuse'} and all(x['n']==32 for x in times.values()),'timing roles')
                    row['times']=times
                    # This output duplicates an already independently qualified SHA. Keep all
                    # logs and the quality capture; remove only our generated timing duplicate.
                    output.unlink();row['exact_duplicate_removed']=True
                check(sum(x.stat().st_size for x in WORK.rglob('*') if x.is_file())<=r['scratch_cap_bytes'],'scratch cap')
                row['completed']=True;common.dump(folder/'result.json',row);print(l,k,f,'PASS',row.get('times'),flush=True)
        finally:
            complete=len(rows)==len(schedule) and all(x['completed'] for x in rows)
            result={'scope':r['scope'],'phase':phase,'complete':complete,'rows':rows}
            if complete and phase=='bench':
                result['median_window_p50_ms']={l:{k:statistics.median(x['times']['window_reuse']['p50_ms'] for x in rows if x['level']==l and x['variant']==k) for k in ('base','candidate')} for l in ('s2','s3')}
            common.dump(out/'summary.json',result)
    check(complete,'campaign failed')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--prepare',action='store_true');a.add_argument('--local-authorized',choices=('quality','bench'));v=a.parse_args();check(v.prepare!=bool(v.local_authorized),'one phase');prepare() if v.prepare else run(v.local_authorized)
