#!/usr/bin/env python3
"""CPU preflight or explicitly reserved TFix quality and exact ABBA full window, no reroll."""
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


def load(phase):
    b=json.loads(p.REC.read_text());r=json.loads(pre.OUT.read_text());assert p.sha(p.REC)==r['prepare_sha256'] and p.sha(p.HERE/'arithmetic-v1.json')==r['arithmetic_sha256']
    for v in ('candidate','base'):
        assert p.sha(r[v+'_runner']['path'])==r[v+'_runner']['sha256'] and pre.inventory(Path(r[v+'_cache']))==r[v+'_cache_initial']
    for label,f in r['fixtures'].items():
        assert p.sha(f['input'])==f['input_sha256'] and p.sha(f['old_output'])==f['expected_sha256']
        assert all(p.sha(f['manifests'][i])==f['manifests'][i+1] for i in (0,2))
    if phase=='quality002' or phase=='abba':assert json.loads((p.HERE/'quality013/result.json').read_text())['completed']
    if phase=='abba':assert json.loads((p.HERE/'quality002/result.json').read_text())['completed']
    out=p.HERE/phase;assert not out.exists()
    count=4 if phase=='abba' else 1;used=sum(x.stat().st_size for x in p.DEST.rglob('*') if x.is_file());assert used+count*r['fixtures']['013']['bytes']+8*1024**2<=r['scratch_cap_bytes'] and shutil.disk_usage(p.DEST).free>count*r['fixtures']['013']['bytes']+64*1024**2
    return b,r,out


def cell(r,variant,label,name,folder,bench):
    rec=r['fixtures'][label];exe=r[variant+'_runner']['path'];cache=Path(r[variant+'_cache']);before=pre.inventory(cache);assert before==r[variant+'_cache_initial']
    output=p.DEST/(name+'.f16');assert not output.exists();argv=[exe,'run',str(cache),rec['input'],str(output),*rec['manifests'],'tuned','bench' if bench else 'quality'];common.dump(folder/'command.json',argv)
    result={'variant':variant,'fixture':label,'phase':name,'completed':False};common.graphics_preflight(folder);common.snapshot(folder/'gpu-before.csv')
    env=os.environ.copy();env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    try:
        log=folder/'run.log'
        with log.open('wb') as f:process=subprocess.run(['timeout','120',*argv],env=env,stdout=f,stderr=subprocess.STDOUT)
        result['exit_code']=process.returncode;common.check(process.returncode==0,'test GPU exit '+str(process.returncode));text=log.read_text()
        required=('734b8f770247bd1e82eb5a94bb031e31','PASS refus avant GPU','PASS opt-in disabled load/enqueue','PASS 7 encodes, 2 fenetres, 15 vues distinctes, offsets 256 valides, cache repeat exact, bord répété exact')
        common.check(all(x in text for x in required) and not any(x in text for x in ('construit en ','artefact réécrit')),'preuve load-only/ownership/rejeu incomplète')
        after=pre.inventory(cache);common.dump(folder/'cache-after.json',after);common.check(after==before,'plan réseau modifié');result['cached_graphs_exact']=True
        common.check(output.stat().st_size==rec['bytes'],'taille sortie différente');digest=p.sha(output);result.update(output=str(output),output_sha256=digest,expected_sha256=rec['expected_sha256']);common.check(digest==rec['expected_sha256'],'sortie non bit-identique à référence indépendante qualifiée')
        if bench:
            times={}
            for role,n,m95,p95,total in re.findall(r'^GPU_TIME (\w+) (\d+) ([0-9.]+) ([0-9.]+) ([0-9.]+)$',text,re.M):times[role]={'samples':int(n),'p50_ms':float(m95),'p95_ms':float(p95),'total_ms':float(total)}
            common.check(set(times)=={'encode','window_reuse'} and all(x['samples']==32 for x in times.values()),'timings per-role absents');result['times']=times
        result['completed']=True
    except Exception as e:result['reason']=str(e)
    finally:common.snapshot(folder/'gpu-after.csv');common.dump(folder/'result.json',result)
    print(json.dumps(result),flush=True);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=('quality013','quality002','abba'),required=True);parser.add_argument('--local-authorized',action='store_true');a=parser.parse_args();b,r,out=load(a.phase)
    if not a.local_authorized:print('CPU preflight PASS',a.phase);return 0
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as lock1,(p.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as lock2:
        for lock in (lock1,lock2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();common.dump(out/'identity.json',{'prepare_sha256':p.sha(p.REC),'preflight_sha256':p.sha(pre.OUT),'phase':a.phase})
        if a.phase!='abba':
            result=cell(r,'candidate',a.phase[-3:],a.phase,out,False);return 0 if result['completed'] else 3
        rows=[]
        for variant,name in r['bench_schedule']:
            folder=out/name;folder.mkdir();result=cell(r,variant,'013','bench-'+name,folder,True);rows.append(result)
            if not result['completed']:break
        good=len(rows)==4 and all(x['completed'] for x in rows);summary={'completed':good,'rows':rows,'scope':'unmodified normal loadonly-v3 runner, ABBA same exact 5 network plans and fixture, 1s warm/32 samples each encode and full window reuse, output bit-identical, no profiling extra timestamps'}
        if good:summary['median_two_runs']={v:{role:{k:statistics.median(x['times'][role][k] for x in rows if x['variant']==v) for k in ('p50_ms','p95_ms')} for role in ('encode','window_reuse')} for v in ('base','candidate')}
        common.dump(out/'summary.json',summary);return 0 if good else 3


if __name__=='__main__':sys.exit(main())
