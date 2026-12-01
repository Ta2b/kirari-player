"""Preflight CPU du vrai backend privé ; aucune création Vulkan sans réservation explicite."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

job=Path(__file__).resolve().parent;root=job.parents[4]
sys.path.insert(0,str(job.parent/'window-corrected-v1'))
from qualify import models,oracle,stat,snapshot,fixture_root
from qualify_reader import graphics_preflight


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def check(ok,what):
    if not ok:raise RuntimeError(what)


def dump(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')


def artifact_identity(cache):
    rows={str(p.relative_to(cache)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in cache.rglob('*.ajpvk')}
    check(len(rows)==5 and all('private3-fixed' in k for k in rows),'cinq artefacts fixes privés v3 attendus')
    return rows


def full_stat(path,reference):
    result=stat(path,reference)
    a=np.fromfile(path,dtype='<f2').astype(np.float32).reshape(3,-1);b=np.fromfile(reference,dtype='<f4').reshape(3,-1)
    result['rgb_psnr_db']=[float(-20*np.log10(max(float(np.sqrt(np.mean((x-y).astype(np.float64)**2))),1e-150))) for x,y in zip(a,b)]
    return result


def preflight(folder,first):
    receipt=json.loads((job/'relink-receipt.json').read_text());p=receipt['private_window'];exe=Path(p['path'])
    check(p['cpu_help'] and not p['gpu'] and sha(exe)==p['sha256'],'harnais RAM différent')
    for q in receipt['outputs'].values():check(sha(q['path'])==q['sha256'],'archive/module/app modifié')
    check(receipt['boundary']['stock']==receipt['boundary']['private'] and receipt['boundary']['stock']['abi']==66,'ABI/layout')
    check(len(receipt['shaders'])==9 and receipt['embedded_check'].startswith('CPU PASS'),'shaders embarqués non vérifiés')
    for name,proof in receipt['window_proofs'].items():
        path=job.parent/'window-corrected-v1'/name/'summary.json';result=json.loads(path.read_text())
        check(sha(path)==proof and result['complete'] and result['flow_barrier_pass'],'fenêtre indépendante non qualifiée')
    stock=models();auth=oracle(folder,first)
    enc=Path(stock[0]['path']);win=Path(stock[1]['path'])
    enc=enc.with_name(enc.name.removesuffix('-encode.onnx')+'.tfixfused')
    win=win.with_name(win.name.removesuffix('-bloc0.onnx')+'.tfixfused')
    manifests=[{'role':'encoder','path':str(enc),'sha256':sha(enc)},{'role':'window','path':str(win),'sha256':sha(win)}]
    return exe,receipt,stock,auth,manifests


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',type=Path)
    p.add_argument('--fixtures',type=Path,default=fixture_root);p.add_argument('--first',type=int,choices=(2,13),default=13);a=p.parse_args()
    exe,receipt,stock,proof,manifests=preflight(a.fixtures,a.first)
    if not a.local_authorized:
        subprocess.run([str(exe),'--help'],check=True,timeout=20)
        print('CPU PASS : ABI, 9 shaders, fenêtres qualifiées, archives, manifeste/5 pièces et oracles SHA ; aucun GPU');raise SystemExit(0)
    check(a.out and not a.out.exists() and a.out.resolve().parent==job,'sortie neuve locale')
    out=a.out.resolve();prefix=f'first{a.first:03}'
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(root/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for l in (l1,l2):fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();graphics_preflight(out);snapshot(out/'gpu-before.csv')
        dump(out/'contract.json',{'relink':receipt,'pieces':stock,'manifests':manifests,'oracle_fixture':proof,'psnr_min_db':52,'repeat_exact':True,'tuning':False})
        try:
            t=Path(tempfile.mkdtemp(dir='/dev/shm',prefix='kirari-tfix-reviewed-quality.'));cache=t/'cache'
            args=[v for q in manifests for v in (q['path'],q['sha256'])]
            env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','VK_DRIVER_FILES':'/usr/share/vulkan/icd.d/nvidia_icd.json',
                 'XDG_CACHE_HOME':str(t/'xdg-cache'),'__GL_SHADER_DISK_CACHE_PATH':str(t/'nv-cache')}
            result={'complete':False,'timing':False,'raw_and_cache_ram':str(t),'phases':{}}
            for phase in ('cold','warm'):
                r=t/(phase+'.f16')
                argv=[str(exe),'run',str(cache),str(a.fixtures/f'{prefix}.rgb.f16'),str(r),*args]
                dump(out/(phase+'.command.json'),argv)
                with (out/(phase+'.log')).open('w') as f:
                    try:code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=180).returncode
                    except subprocess.TimeoutExpired:code=124;f.write('\nTIMEOUT 180s\n')
                row={'returncode':code,'outputs':{}}
                for name,path in [('rgb',r),('rgb_repeat_failure',Path(str(r)+'.repeat.f16'))]:
                    if path.exists():row['outputs'][name]={'sha256':sha(path),**full_stat(path,a.fixtures/f'{prefix}.output.ref.f32')}
                result['phases'][phase]=row;dump(out/'summary.json',result)
                log=(out/(phase+'.log')).read_text(errors='replace')
                check(code==0 and 'rgb' in row['outputs'] and row['outputs']['rgb']['pass'] and
                      'PASS refus avant GPU' in log and 'PASS opt-in disabled' in log and 'bord répété exact' in log,
                      'porte privée/guards échoués')
                row['artifacts']=artifact_identity(cache)
                row['constructed']='construit en ' in log
                if phase=='cold':check(row['constructed'],'froid réel non attesté')
                else:
                    cold=result['phases']['cold']
                    check(not row['constructed'] and row['artifacts']==cold['artifacts'] and
                          row['outputs']['rgb']['sha256']==cold['outputs']['rgb']['sha256'],
                          'cache chaud/sortie non reproductible')
            result['cache_bytes']=sum(x['bytes'] for x in result['phases']['warm']['artifacts'].values())
            result['complete']=result['cache_bytes']<200*1024*1024
            dump(out/'summary.json',result);print(result,flush=True);check(result['complete'],'cache hors budget')
        finally:snapshot(out/'gpu-after.csv')
