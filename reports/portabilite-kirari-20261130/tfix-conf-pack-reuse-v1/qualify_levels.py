#!/usr/bin/env python3
"""Conf two-phase S2/S3; four independent previously qualified fixed cache cases, exact bytes, no reroll."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import prepare as p
import preflight as pre
from reader_run import common

HERE=p.HERE/'levels-conf-fixed';REC=HERE/'prepare.json';OUT=HERE/'quality';DEST=p.UP/'tfix-conf-levels-fixed-v1';CAP=80*1024**2
LEVELS=('s2','s3');LABELS=('013','002')


def prepare_new():
    assert not HERE.exists() and not DEST.exists() and shutil.disk_usage(p.UP).free>CAP+128*1024**2
    b=json.loads((p.HERE/'preflight-v1.json').read_text());runner=b['candidate_runner'];assert p.sha(runner['path'])==runner['sha256'] and json.loads((p.HERE/'abba/summary.json').read_text())['completed']
    HERE.mkdir();DEST.mkdir();models={}
    for level in LEVELS:
        prior=p.PUB/('gpu-'+level+'-v1');c=json.loads((prior/'contract.json').read_text());s=json.loads((prior/'summary.json').read_text());assert s['complete'] and c['level']==level and c['floor_db']==52 and c['cache_namespace']=='private4-public-stock-fixed';scratch=Path(s['scratch']);oldcache=scratch/'cache';oldinv=pre.inventory(oldcache);assert len(oldinv)==5
        for label in LABELS:
            phase=s['phases']['warm-first'+label];assert phase['returncode']==0 and phase['outputs']['rgb']['pass'] and phase['outputs']['rgb']['psnr_db']>=52 and set(phase['artifacts'])==set(oldinv)
            assert all(oldinv[n]['sha256']==v['sha256'] for n,v in phase['artifacts'].items())
        dest=DEST/level/'cache';(dest/'vulkan').mkdir(parents=True);files={n:{'source':str(oldcache/n),'sha256':v['sha256']} for n,v in oldinv.items()}
        for n,v in files.items():shutil.copy2(v['source'],dest/n);assert p.sha(dest/n)==v['sha256']
        manifests=[];pieces=[]
        for i in c['manifests']:assert p.sha(i['path'])==i['sha256'];manifests.extend((i['path'],i['sha256']))
        for i in c['pieces']:assert p.sha(i['path'])==i['sha256'];pieces.append({'path':i['path'],'sha256':i['sha256']})
        assert len(manifests)==4 and len(pieces)==5
        fixtures={}
        for label in LABELS:
            phase=s['phases']['warm-first'+label];prior_file=scratch/('warm-first'+label+'.f16');source=c['windows'][str(int(label))]['identity']['source_rgb'];oracle=Path(c['windows'][str(int(label))]['output']);oracle_proof=c['windows'][str(int(label))]['identity']['files'][oracle.name]
            assert p.sha(source['path'])==source['sha256'] and p.sha(prior_file)==phase['outputs']['rgb']['sha256'] and p.sha(oracle)==oracle_proof['sha256'] and prior_file.stat().st_size==12441600
            fixtures[label]={'input':source,'expected_output':{'path':str(prior_file),'sha256':phase['outputs']['rgb']['sha256'],'bytes':prior_file.stat().st_size},'independent_oracle':{'path':str(oracle),'sha256':oracle_proof['sha256']},'prior_quality':phase['outputs']['rgb']}
        models[level]={'summary_sha256':p.sha(prior/'summary.json'),'contract_sha256':p.sha(prior/'contract.json'),'cache':str(dest),'cache_initial':pre.inventory(dest),'original_cache':str(oldcache),'original_cache_inventory':oldinv,'manifests':manifests,'pieces':pieces,'fixtures':fixtures,'floor_db':52}
    receipt={'scope':'quality only: S2/S3 public private4 FIXED warm load-only, new conf shader, 013+002; unchanged old independent 52dB oracle plus stronger bit exact gate, no timing','gpu_accessed':False,'runner':runner,'models':models,'cap_bytes':CAP,'schedule':[(level,label) for level in LEVELS for label in LABELS]};initial=sum(x.stat().st_size for x in DEST.rglob('*') if x.is_file());assert initial+4*12441600+16*1024**2<CAP;receipt['scratch_initial_bytes']=initial;REC.write_text(json.dumps(receipt,indent=2)+'\n')


def preflight():
    assert not OUT.exists();r=json.loads(REC.read_text());assert p.sha(r['runner']['path'])==r['runner']['sha256']
    for level,v in r['models'].items():
        prior=p.PUB/('gpu-'+level+'-v1');assert p.sha(prior/'summary.json')==v['summary_sha256'] and p.sha(prior/'contract.json')==v['contract_sha256']
        assert pre.inventory(Path(v['cache']))==v['cache_initial'] and pre.inventory(Path(v['original_cache']))==v['original_cache_inventory']
        assert all(p.sha(i['path'])==i['sha256'] for i in v['pieces']);assert all(p.sha(f)==h for f,h in zip(v['manifests'][::2],v['manifests'][1::2],strict=True))
        for f in v['fixtures'].values():assert all(p.sha(i['path'])==i['sha256'] for i in (f['input'],f['expected_output'],f['independent_oracle']))
    return r


def one(r,level,label,folder):
    v=r['models'][level];f=v['fixtures'][label];cache=Path(v['cache']);assert pre.inventory(cache)==v['cache_initial'];output=DEST/level/('candidate-'+label+'.f16');assert not output.exists()
    argv=[r['runner']['path'],'run',str(cache),f['input']['path'],str(output),*v['manifests'],'fixed','quality'];common.dump(folder/'command.json',argv);common.graphics_preflight(folder);common.snapshot(folder/'gpu-before.csv');result={'level':level,'fixture':label,'completed':False};env=os.environ.copy();env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    try:
        log=folder/'run.log'
        with log.open('wb') as stream:proc=subprocess.run(['timeout','120',*argv],env=env,stdout=stream,stderr=subprocess.STDOUT)
        result['exit_code']=proc.returncode;common.check(proc.returncode==0,'GPU runtime exit '+str(proc.returncode));text=log.read_text()
        markers=('734b8f770247bd1e82eb5a94bb031e31','PASS refus avant GPU','PASS opt-in disabled load/enqueue','PASS 7 encodes, 2 fenetres, 15 vues distinctes, offsets 256 valides, cache repeat exact, bord répété exact');common.check(all(x in text for x in markers) and not any(x in text for x in ('construit en ','artefact réécrit')),'preuve load-only/ownership/rejeu incomplète')
        after=pre.inventory(cache);common.dump(folder/'cache-after.json',after);common.check(after==v['cache_initial'] and pre.inventory(Path(v['original_cache']))==v['original_cache_inventory'],'plan modifié');result['cache_unchanged']=True
        common.check(output.stat().st_size==f['expected_output']['bytes'],'sortie taille différente');digest=p.sha(output);result.update(output=str(output),output_sha256=digest,expected_sha256=f['expected_output']['sha256']);common.check(digest==f['expected_output']['sha256'],'sortie non bit-identique à référence indépendante qualifiée')
        result['prior_independent_oracle_metrics']=f['prior_quality'];result['completed']=True
    except Exception as e:result['reason']=str(e)
    finally:common.snapshot(folder/'gpu-after.csv');common.dump(folder/'result.json',result)
    print(json.dumps({k:result.get(k) for k in ('level','fixture','completed','exit_code','reason','output_sha256')}),flush=True);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group();mode.add_argument('--prepare',action='store_true');mode.add_argument('--local-authorized',action='store_true');a=parser.parse_args()
    if a.prepare:prepare_new()
    r=preflight()
    if not a.local_authorized:print('CPU TFix conf S2/S3 fixed warm preflight PASS',r['scratch_initial_bytes']);return 0
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as lock1,(p.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as lock2:
        for lock in (lock1,lock2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        OUT.mkdir();rows=[]
        for level,label in r['schedule']:
            folder=OUT/(level+'-'+label);folder.mkdir();result=one(r,level,label,folder);rows.append(result)
            if not result['completed']:break
        good=len(rows)==4 and all(z['completed'] for z in rows);common.dump(OUT/'summary.json',{'completed':good,'rows':rows,'prepare_sha256':p.sha(REC),'scope':r['scope']});return 0 if good else 3


if __name__=='__main__':sys.exit(main())
