"""Tuned exact du lecteur vs fixed exact : oracle CPU entier puis chrono ABBA sans build."""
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

job=p.job;root=p.root;up=p.up


def preflight(strict_match=False):
    c=p.preflight();receipt=job/('loadonly-build-receipt-v3.json' if strict_match else 'loadonly-build-receipt.json');build=json.loads(receipt.read_text())
    p.check(not build['gpu'] and build['no_builder_calls'] and build['relink_sha256']==c['receipt_sha256'],'build load-only')
    for key in ('exe','object','generated_source','original_source'):p.check(p.sha(build[key]['path'])==build[key]['sha256'],'binaire/source modifié')
    fixed=json.loads((job/'gpu-s1-v1/summary.json').read_text());reader=json.loads((job/'gpu-reader-v1/result.json').read_text())
    p.check(fixed['complete'] and reader['complete'],'preuve de base manquante')
    fixed_set=fixed['phases']['warm-first013']['artifacts'];p.check(fixed_set==fixed['phases']['cold-first013']['artifacts'],'fixed cache')
    tuned_set={n:i for n,i in reader['results']['on-s1-warm']['plans'].items() if 'private4-public-stock-tuned' in n}
    p.check(tuned_set=={n:i for n,i in reader['results']['on-s1-cold']['plans'].items() if 'private4-public-stock-tuned' in n},'tuned cache')
    base={'fixed':Path(fixed['scratch'])/'cache','tuned':Path(json.loads((job/'gpu-reader-v1/scratch.json').read_text())['path'])/'profil/.cache/kirari/engines'}
    variants={}
    for name,rows in (('fixed',fixed_set),('tuned',tuned_set)):
        p.check(len(rows)==5,'5 plans attendus');variants[name]={}
        for n,i in rows.items():
            path=base[name]/n;p.check(path.stat().st_size==i['bytes'] and p.sha(path)==i['sha256'] and f'private4-public-stock-{name}' in n,'plan source modifié')
            variants[name][n]={**i,'path':str(path)}
    if strict_match:
        proof=build['key_proof'];p.check(build['strict_precision_matches_existing']=={'fixed':False,'tuned':True} and p.sha(proof['path'])==proof['sha256'] and
                                        'fixed normal 5/5, tuned strict 5/5' in Path(proof['path']).read_text(),'strict key proof')
    return {'gpu':False,'exe':build['exe'],'loadonly_build_sha256':p.sha(receipt),'fixed_proof':p.sha(job/'gpu-s1-v1/summary.json'),
            'reader_proof':p.sha(job/'gpu-reader-v1/result.json'),'variants':variants,'s1':c,'quality_schedule':[['fixed',13],['fixed',2],['tuned',13],['tuned',2]],
            'benchmark_schedule':['fixed','tuned','tuned','fixed'],'samples_per_role':32,'warm_per_role_s':1,'cap_per_process_s':45,'scratch_budget_bytes':150*1024**2,
            'strict_precision_matches_existing':{'fixed':False,'tuned':strict_match},'scope':'existing recipes fixed-normal and tuned-strict, not pure autotuning effect' if strict_match else 'original harness v2'}


def plans(cache):return {str(x.relative_to(cache)):{'bytes':x.stat().st_size,'sha256':p.sha(x)} for x in cache.rglob('*.ajpvk')}


def run(out,c):
    p.check(out.parent==job and not out.exists() and shutil.disk_usage(up).free>1024**3,'sortie/espace privé')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(root/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();p.dump(out/'contract.json',c);p.graphics_preflight(out);p.snapshot(out/'gpu-before.csv')
        td=Path(tempfile.mkdtemp(dir=up,prefix='kirari-tfix-private4-loadonly.'));p.dump(out/'scratch.json',{'path':str(td)})
        env={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')}
        env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',
                   XDG_CACHE_HOME=str(td/'xdg'),__GL_SHADER_DISK_CACHE_PATH=str(td/'nv'))
        expected={}
        for variant,rows in c['variants'].items():
            cache=td/variant;expected[variant]={}
            for n,i in rows.items():
                dst=cache/n;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(i['path'],dst);dst.chmod(0o400)
                expected[variant][n]={k:i[k] for k in ('sha256','bytes')}
            p.check(plans(cache)==expected[variant],'copie exacte')
        args=[v for m in c['s1']['manifests'] for v in (m['path'],m['sha256'])]
        result={};baseline={}
        def phase(label,variant,first,bench):
            cache=td/variant;r=td/(label+'.f16');prefix=f'first{first:03}'
            argv=[c['exe']['path'],'run',str(cache),str(p.fixture_root/(prefix+'.rgb.f16')),str(r),*args,variant,'bench' if bench else 'quality']
            p.check(plans(cache)==expected[variant],'cache avant')
            p.dump(out/(label+'.command.json'),argv);p.snapshot(out/(label+'.gpu-before.csv'))
            with (out/(label+'.log')).open('wb') as f:
                try:code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=c['cap_per_process_s']).returncode
                except subprocess.TimeoutExpired:code=124;f.write(b'\nTIMEOUT\n')
            p.snapshot(out/(label+'.gpu-after.csv'))
            log=(out/(label+'.log')).read_text(errors='replace');row={'returncode':code,'variant':variant,'first':first,'bench':bench}
            if r.exists():row['output']={'sha256':p.sha(r),**p.full_stat(r,p.fixture_root/(prefix+'.output.ref.f32'))}
            row['cache_before_after_exact']=plans(cache)==expected[variant];p.dump(out/(label+'.raw-result.json'),row)
            p.check(code==0 and row.get('output',{}).get('pass') and row['cache_before_after_exact'] and 'construit en ' not in log and
                    all(s in log for s in ('PASS refus avant GPU','PASS opt-in disabled','bord répété exact')),'porte 52 dB, identité ou replay refusée')
            inputs=re.findall(r'^LOADED_INPUT (\S+) ([a-f0-9]{64})$',log,re.M)
            p.check(len(inputs)==5 and dict(inputs)=={Path(n).name:i['sha256'] for n,i in expected[variant].items()},'5 octets SHA à load différents')
            if not bench:baseline[(variant,first)]=row['output']['sha256']
            else:
                p.check(row['output']['sha256']==baseline[(variant,first)],'mesure autre sortie')
                gpu=re.findall(r'^GPU_TIME (\w+) (\d+) (\S+) (\S+) (\S+)$',log,re.M)
                service=re.findall(r'^SERVICE (\w+) (\d+) (\S+)$',log,re.M)
                p.check(len(gpu)==2 and len(service)==64 and {r[0] for r in gpu}=={'encode','window_reuse'},'timestamps incomplets')
                row['timing']={}
                for role,n,med,p95,total in gpu:
                    s=[float(v) for key,i,v in service if key==role];indices=[int(i) for key,i,v in service if key==role]
                    p.check(int(n)==32 and indices==list(range(32)) and len(s)==32 and all(v>0 for v in s),'32 mesures')
                    row['timing'][role]={'n':32,'gpu_p50_ms':float(med),'gpu_p95_ms':float(p95),'gpu_total_ms':float(total),
                                         'service_p50_ms':statistics.median(s),'service_p95_ms':sorted(s)[30],'service_samples_ms':s}
            size=sum(x.stat().st_size for x in td.rglob('*') if x.is_file());p.check(size<=c['scratch_budget_bytes'],'scratch >150M')
            row['scratch_bytes']=size;p.dump(out/(label+'.result.json'),row);result[label]=row;print(label,row['output']['psnr_db'],'dB',row.get('timing',{}),flush=True)
        try:
            for variant,first in c['quality_schedule']:phase(f'quality-{variant}-{first:03}',variant,first,False)
            for i,variant in enumerate(c['benchmark_schedule'],1):phase(f'bench-{i}-{variant}',variant,13,True)
            p.dump(out/'summary.json',{'complete':True,'scope':'latence isolée, pas de qualification cadence ni preuve portable AMD/Intel','results':result,'scratch':str(td)})
        finally:p.snapshot(out/'gpu-after.csv')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--local-authorized',action='store_true');a.add_argument('--out',type=Path,required=True);a.add_argument('--strict-match',action='store_true');a=a.parse_args();c=preflight(a.strict_match)
    if a.local_authorized:run(a.out.resolve(),c)
    else:p.dump(a.out.resolve(),c);print('CPU PASS exact 5+5 plans, 4 oracle passes then ABBA 32/role; no GPU')
