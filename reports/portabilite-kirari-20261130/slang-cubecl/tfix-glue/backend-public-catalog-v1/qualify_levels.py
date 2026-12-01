"""S2/S3 private4 catalogue public, mêmes oracles et garde que private3. Prévol CPU par défaut."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import qualify_s1 as p

job=p.job;root=p.root;up=p.up
prior=job.parent/'backend-private-levels-v1'


def verify(info):
    q=Path(info['path']);p.check(q.stat().st_size==info['bytes'] and p.sha(q)==info['sha256'],'fichier modèle/oracle modifié');return q


def preflight(level):
    c=p.preflight();audit=json.loads((prior/'level-audit.json').read_text())['levels'][level]
    p.check(p.sha(audit['source'])==audit['sha256'] and len(audit['pieces'])==5,'modèle source')
    for row in audit['pieces'].values():verify(row)
    roles=[]
    for role,piece in (('encoder','encode'),('window','bloc0')):
        path=Path(audit['pieces'][piece]['path']);m=path.with_name(path.name.removesuffix(f'-{piece}.onnx')+'.tfixfused')
        p.check(f'-fusion1-{role}-half-540x960-{audit["sha256"][:16]}' in m.name and m.is_file(),'manifest')
        roles.append({'role':role,'path':str(m),'sha256':p.sha(m)})
    receipt=prior/f'oracle-{level}.json';oracle=json.loads(receipt.read_text())
    p.check(not oracle['gpu'] and oracle['level']==level and oracle['source_model_sha256']==audit['sha256'] and
            oracle['providers']==['CPUExecutionProvider'],'oracle autre modèle')
    windows={}
    for w in oracle['windows']:
        first=w['first'];prefix=f'first{first:03}'
        p.check(w['model_sha256']==audit['sha256'],'poids oracle');rgb=verify(w['source_rgb'])
        for info in w['files'].values():verify(info)
        windows[str(first)]={'rgb':str(rgb),'output':str(verify(w['files'][prefix+'.output.ref.f32'])),'identity':w}
    p.check(set(windows)=={'13','2'},'2 fenêtres')
    return {'level':level,'receipt_sha256':c['receipt_sha256'],'exe':c['exe'],'exe_sha256':c['exe_sha256'],'source_sha256':audit['sha256'],
            'pieces':audit['pieces'],'manifests':roles,'windows':windows,'oracle_receipt_sha256':p.sha(receipt),'floor_db':52,
            'cache_namespace':c['cache_namespace'],'scratch_budget_bytes':c['scratch_budget_bytes'],'phases':c['phases']}


def run(out,c):
    s1=json.loads((job/'gpu-s1-v1/summary.json').read_text())
    p.check(s1['complete'],'S1 fixed qualification préalable')
    p.check(out.parent==job and not out.exists() and shutil.disk_usage(up).free>1024**3,'sortie/espace privé')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(root/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();p.dump(out/'contract.json',c);p.graphics_preflight(out);p.snapshot(out/'gpu-before.csv')
        td=Path(tempfile.mkdtemp(dir=up,prefix=f'kirari-tfix-private4-{c["level"]}.'));cache=td/'cache';p.dump(out/'scratch.json',{'path':str(td)})
        env={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')}
        env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',
                   XDG_CACHE_HOME=str(td/'xdg'),__GL_SHADER_DISK_CACHE_PATH=str(td/'nv'))
        args=[v for m in c['manifests'] for v in (m['path'],m['sha256'])];rows={}
        try:
            for label,first in (('cold-first013','13'),('warm-first013','13'),('warm-first002','2')):
                w=c['windows'][first];r=td/(label+'.f16');argv=[c['exe'],'run',str(cache),w['rgb'],str(r),*args]
                p.dump(out/(label+'.command.json'),argv)
                with (out/(label+'.log')).open('wb') as f:
                    try:rc=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=180).returncode
                    except subprocess.TimeoutExpired:rc=124;f.write(b'\nTIMEOUT\n')
                row={'returncode':rc,'outputs':{}}
                for n,q in [('rgb',r),('rgb_repeat_failure',Path(str(r)+'.repeat.f16'))]:
                    if q.exists():row['outputs'][n]={'sha256':p.sha(q),**p.full_stat(q,Path(w['output']))}
                p.dump(out/(label+'.raw-result.json'),row);log=(out/(label+'.log')).read_text(errors='replace')
                p.check(rc==0 and row['outputs']['rgb']['pass'] and all(s in log for s in ('PASS refus avant GPU','PASS opt-in disabled','bord répété exact')),'porte 52dB')
                row['artifacts']=p.artifacts(cache,c);p.check(all(f'temporalfix_{c["level"]}_' in n for n in row['artifacts']),'niveau plan')
                row['constructed']='construit en ' in log
                if label=='cold-first013':p.check(row['constructed'],'froid')
                else:
                    cold=rows['cold-first013'];p.check(not row['constructed'] and row['artifacts']==cold['artifacts'],'warm cache modifié')
                    if label=='warm-first013':p.check(row['outputs']['rgb']['sha256']==cold['outputs']['rgb']['sha256'],'warm sortie différente')
                row['scratch_bytes']=sum(x.stat().st_size for x in td.rglob('*') if x.is_file());p.check(row['scratch_bytes']<=c['scratch_budget_bytes'],'budget scratch')
                p.dump(out/(label+'.result.json'),row);rows[label]=row;print(c['level'],label,row['outputs']['rgb']['psnr_db'],'dB',flush=True)
            p.dump(out/'summary.json',{'complete':True,'level':c['level'],'phases':rows,'scratch':str(td),'timing':False})
        finally:p.snapshot(out/'gpu-after.csv')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--level',choices=('s2','s3'),required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--local-authorized',action='store_true');v=a.parse_args();c=preflight(v.level)
    if v.local_authorized:run(v.out.resolve(),c)
    else:p.dump(v.out.resolve(),c);print('CPU PASS',v.level,'private4',c['floor_db'],'dB same oracle, no GPU')
