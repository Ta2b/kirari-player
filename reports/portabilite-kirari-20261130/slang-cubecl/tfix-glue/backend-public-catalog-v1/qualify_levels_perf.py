"""Comparatif S2/S3 fixed exact : ABBA isolé, 32 mesures par rôle après garde préalable, 1s warm."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile

import qualify_s1 as p
import qualify_levels as levels
from qualify_loadonly import plans

job=p.job;root=p.root;up=p.up


def preflight():
    rec=job/'loadonly-build-receipt-v3.json';build=json.loads(rec.read_text())
    p.check(not build['gpu'] and build['no_builder_calls'] and p.sha(build['exe']['path'])==build['exe']['sha256'],'load-only binaire')
    variants={}
    for level in ('s2','s3'):
        c=levels.preflight(level);proof=job/f'gpu-{level}-v1/summary.json';s=json.loads(proof.read_text());rows=s['phases']
        p.check(s['complete'] and len(rows)==3 and all(x['outputs']['rgb']['pass'] for x in rows.values()),'oracles préalables absents')
        reference=rows['warm-first013'];cache=Path(s['scratch'])/'cache';seeds={}
        p.check(reference['artifacts']==rows['cold-first013']['artifacts']==rows['warm-first002']['artifacts'],'plans qualification différents')
        for n,i in reference['artifacts'].items():
            path=cache/n;p.check(path.stat().st_size==i['bytes'] and p.sha(path)==i['sha256'],'plan source différent')
            seeds[n]={**i,'path':str(path)}
        variants[level]={'contract':c,'quality_proof_sha256':p.sha(proof),'output_sha256':reference['outputs']['rgb']['sha256'],'plans':seeds}
    return {'gpu':False,'exe':build['exe'],'loadonly_build_sha256':p.sha(rec),'variants':variants,'schedule':['s2','s3','s3','s2'],
            'samples_per_role':32,'warm_per_role_s':1,'cap_per_process_s':45,'scratch_budget_bytes':150*1024**2,
            'scope':'fixed-normal S2/S3 demi-1080p isolated, no claim tuned or reader performance'}


def timing(log):
    gpu=re.findall(r'^GPU_TIME (\w+) (\d+) (\S+) (\S+) (\S+)$',log,re.M);service=re.findall(r'^SERVICE (\w+) (\d+) (\S+)$',log,re.M)
    p.check(len(gpu)==2 and len(service)==64 and {r[0] for r in gpu}=={'encode','window_reuse'},'timestamps incomplets')
    result={}
    for role,n,med,p95,total in gpu:
        s=[float(v) for key,i,v in service if key==role];indices=[int(i) for key,i,v in service if key==role]
        p.check(int(n)==32 and indices==list(range(32)) and len(s)==32 and all(v>0 for v in s),'32 mesures')
        result[role]={'n':32,'gpu_p50_ms':float(med),'gpu_p95_ms':float(p95),'gpu_total_ms':float(total),
                       'service_p50_ms':statistics.median(s),'service_p95_ms':sorted(s)[30],'service_samples_ms':s}
    return result


def run(out,c):
    p.check(out.parent==job and not out.exists() and shutil.disk_usage(up).free>1024**3,'sortie/espace privé')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(root/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();p.dump(out/'contract.json',c);p.graphics_preflight(out);p.snapshot(out/'gpu-before.csv')
        td=Path(tempfile.mkdtemp(dir=up,prefix='kirari-tfix-levels-perf.'));p.dump(out/'scratch.json',{'path':str(td)})
        env={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')}
        env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',
                   XDG_CACHE_HOME=str(td/'xdg'),__GL_SHADER_DISK_CACHE_PATH=str(td/'nv'))
        expected={}
        for level,v in c['variants'].items():
            cache=td/level;expected[level]={}
            for n,i in v['plans'].items():
                dst=cache/n;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(i['path'],dst);dst.chmod(0o400)
                expected[level][n]={k:i[k] for k in ('sha256','bytes')}
            p.check(plans(cache)==expected[level],'copie exacte')
        result={}
        try:
            for i,level in enumerate(c['schedule'],1):
                v=c['variants'][level];w=v['contract']['windows']['13'];cache=td/level;label=f'bench-{i}-{level}';r=td/(label+'.f16')
                args=[a for m in v['contract']['manifests'] for a in (m['path'],m['sha256'])]
                argv=[c['exe']['path'],'run',str(cache),w['rgb'],str(r),*args,'fixed','bench']
                p.check(plans(cache)==expected[level],'cache avant');p.dump(out/(label+'.command.json'),argv);p.snapshot(out/(label+'.gpu-before.csv'))
                with (out/(label+'.log')).open('wb') as f:
                    try: code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=c['cap_per_process_s']).returncode
                    except subprocess.TimeoutExpired:code=124;f.write(b'\nTIMEOUT\n')
                p.snapshot(out/(label+'.gpu-after.csv'));log=(out/(label+'.log')).read_text(errors='replace')
                row={'returncode':code,'level':level,'cache_before_after_exact':plans(cache)==expected[level]}
                if r.exists():row['output']={'sha256':p.sha(r),**p.full_stat(r,Path(w['output']))}
                p.dump(out/(label+'.raw-result.json'),row)
                p.check(code==0 and row.get('output',{}).get('pass') and row['output']['sha256']==v['output_sha256'] and row['cache_before_after_exact'] and
                        'construit en ' not in log and all(s in log for s in ('PASS refus avant GPU','PASS opt-in disabled','bord répété exact')),'sortie/guard/replay/cache')
                inputs=re.findall(r'^LOADED_INPUT (\S+) ([a-f0-9]{64})$',log,re.M)
                p.check(len(inputs)==5 and dict(inputs)=={Path(n).name:i['sha256'] for n,i in expected[level].items()},'5 octets SHA à load différents')
                row['timing']=timing(log);row['scratch_bytes']=sum(x.stat().st_size for x in td.rglob('*') if x.is_file());p.check(row['scratch_bytes']<=c['scratch_budget_bytes'],'scratch >150M')
                p.dump(out/(label+'.result.json'),row);result[label]=row;print(label,row['output']['psnr_db'],'dB',[(k,v['gpu_p50_ms']) for k,v in row['timing'].items()],flush=True)
            p.dump(out/'summary.json',{'complete':True,'scope':c['scope'],'results':result,'scratch':str(td)})
        finally:p.snapshot(out/'gpu-after.csv')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--local-authorized',action='store_true');a.add_argument('--out',type=Path,required=True);v=a.parse_args();c=preflight()
    if v.local_authorized:run(v.out.resolve(),c)
    else:p.dump(v.out.resolve(),c);print('CPU PASS S2/S3 exact + ABBA fixed 32/role, no GPU')
