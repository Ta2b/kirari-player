"""Qualification isolation Winograd vertical ; CPU dry-run par défaut, aucun chrono."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from oracle import job,root,shapes,sha,dump,fixture,compute

uuid='GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31';driver='620.70.06'
probe_sha='1ec93b6c262b94bf6b70e09e05c1bfab4c5fab7807885f5e5d997a664d96a055'


def check(ok,why):
    if not ok:raise RuntimeError(why)


def snapshot(path):
    s=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=uuid,name,driver_version,temperature.gpu,power.draw,utilization.gpu,clocks.sm,memory.used','--format=csv'],text=True)
    check(uuid in s and driver in s,'RTX/pilote différents');path.write_text(s)


def preflight():
    p=json.loads((job/'shader-plan.json').read_text())['arms']
    for r in p.values():check(sha(r['shader'])==r['sha256'],'module modifié')
    check(sha(job/'probe')==probe_sha,'hôte modifié')
    for k in ('dyadic','actual'):
        f=job/f'odd-{k}';m=json.loads((f/'manifest.json').read_text())
        for name,d in m['sha256'].items():check(sha(f/name)==d,'fixture odd modifiée')
    return p


def numeric(raw,ref,arm,w,h):
    *_,rmap,xmap,direct,vertical,bounds,m=compute(w,h,'actual')
    which='direct' if arm=='direct' else 'vertical';expected=direct if arm=='direct' else vertical
    arr=np.memmap(raw,dtype='<f2',mode='r',shape=(h,w,64));refmm=np.memmap(ref,dtype='<f2',mode='r',shape=(h,w,64))
    breaches=0;ss=0.;n=0;mx=0.;ratio=0.;diffcodes=0
    for y0 in range(0,h,16):
        ys=np.arange(y0,min(y0+16,h));idx=(rmap[ys//2,None],ys[:,None]%2,xmap[None,:])
        ex=expected[idx];tol=bounds[which][idx];got=np.asarray(arr[y0:y0+len(ys)])
        check(np.array_equal(ex.view('<u2'),np.asarray(refmm[y0:y0+len(ys)]).view('<u2')),'oracle matérialisé différent')
        check(np.isfinite(got).all(),'sortie non finie')
        d=np.abs(got.astype(np.float32)-ex.astype(np.float32));breaches+=int(np.sum(d>tol));diffcodes+=int(np.sum(got.view('<u2')!=ex.view('<u2')))
        ss+=float(np.sum(d.astype(np.float64)**2));n+=d.size;mx=max(mx,float(d.max()));ratio=max(ratio,float(np.max(d/tol)))
    return {'n':n,'breaches':breaches,'different_codes':diffcodes,'max_abs_vs_own_cpu':mx,'rms_vs_own_cpu':float(np.sqrt(ss/n)),
            'max_error_over_bound':ratio,'scope':'implementation conformance, not network acceptance'}


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--local-authorized',action='store_true');q.add_argument('--out',type=Path)
    q.add_argument('--shape',choices=('odd','real','both'),default='odd');a=q.parse_args();p=preflight()
    if not a.local_authorized:
        check(a.shape=='odd','GPU shape sur créneau uniquement');subprocess.run([str(job/'probe'),'--help'],check=True)
        print('CPU PASS : 4 modules, hôte, 2 fixtures odd, aucun GPU');raise SystemExit(0)
    check(a.out and not a.out.exists() and a.out.resolve().parent==job,'sortie neuve locale')
    out=a.out.resolve()
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(root/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for l in (l1,l2):fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();snapshot(out/'gpu-before.csv');records=[]
        try:
            for shape in (('odd','real') if a.shape=='both' else (a.shape,)):
                w,h=shapes[shape]
                for kind in ('dyadic','actual'):
                    rec=out/f'{shape}-{kind}';rec.mkdir();t=Path(tempfile.mkdtemp(prefix='kirari-span-vwino.',dir='/dev/shm'))
                    folder=job/f'odd-{kind}' if shape=='odd' else t/'fixture'
                    metrics=json.loads((folder/'manifest.json').read_text()) if shape=='odd' else fixture(folder,w,h,kind)
                    dump(rec/'fixture.json',metrics);dump(rec/'scratch.json',{'path':str(t)})
                    for arm in ('direct','vertical-n2','vertical-n4'):
                        r=rec/arm;r.mkdir();shader=p[f'glsl-halo-stock-{shape}' if arm=='direct' else arm]['shader'];raw=t/f'{arm}.f16'
                        argv=[str(job/'probe'),arm,shader,str(folder),str(raw),str(w),str(h),kind];dump(r/'command.json',argv);snapshot(r/'gpu-before.csv')
                        env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','VK_DRIVER_FILES':'/usr/share/vulkan/icd.d/nvidia_icd.json',
                             'XDG_CACHE_HOME':str(t/'cache'),'__GL_SHADER_DISK_CACHE_PATH':str(t/'nv-cache')}
                        with (r/'run.log').open('w') as f:
                            try:code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=90).returncode
                            except subprocess.TimeoutExpired:code=124;f.write('\nTIMEOUT 90s\n')
                        snapshot(r/'gpu-after.csv');ref=folder/('direct.ref.f16' if arm=='direct' else 'vertical.ref.f16')
                        result={'shape':shape,'kind':kind,'arm':arm,'exitcode':code,'output_sha256':sha(raw) if raw.exists() else None,'expected_sha256':sha(ref),'complete':False}
                        if code==0 and raw.exists() and raw.stat().st_size==ref.stat().st_size:
                            if kind=='dyadic':result['complete']=result['output_sha256']==result['expected_sha256']
                            else:
                                result['numeric']=numeric(raw,ref,arm,w,h);result['complete']=result['numeric']['breaches']==0
                        dump(r/'result.json',result);records.append(result);dump(out/'summary.json',{'records':records,'complete':False});check(result['complete'],'sortie hors porte, scratch conservé')
                        raw.unlink()  # fichier généré ici, après reçu; ne pas accumuler les sorties 540p en RAM.
                    shutil.rmtree(t)  # uniquement scratch privé mkdtemp de ce cas après succès de ses 3 bras.
            dump(out/'summary.json',{'records':records,'complete':True,'timing':False})
        finally:snapshot(out/'gpu-after.csv')
