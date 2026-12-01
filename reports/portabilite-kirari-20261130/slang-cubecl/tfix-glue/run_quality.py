"""Garde qualité de la colle TFix ; CPU par défaut, aucun chrono GPU."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile

from fixture import digest, job, write

root=job.parents[3]
uuid='GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31'
hashes={'tfix_pool.spv':'feb07341d3569b2a6d3e6d5c3465f4ed7d79433440a58dd050b5f17864eefe89',
        'tfix_pyramid.spv':'ff0cff423cf90e63eb3fbae27468ac14e326e19327568a824506e0b99e4249bf',
        'tfix_seed.spv':'8a4ceaa0f2f016d68a777a3b0c6c0ee837e613feb713ba1fe77bbe2717efe284',
        'probe':'4c3b00fc58fb546b15afbdee48210b8d8fbfa8aae36ac60d98c5adc76b5e5a54'}


def check(ok,why):
    if not ok:raise RuntimeError(why)


def snapshot(path):
    s=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=uuid,name,driver_version,temperature.gpu,power.draw,utilization.gpu,clocks.sm,memory.used','--format=csv'],text=True)
    check(uuid in s and '620.70.06' in s,'GPU/pilote différents')
    path.write_text(s)


def dump(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true')
    p.add_argument('--out',type=Path);p.add_argument('--real',action='store_true');a=p.parse_args()
    for n,h in hashes.items():check(digest(job/n)==h,'module/hôte modifié')
    if not a.local_authorized:
        check(not a.real,'créneau requis');print('CPU PASS : quatre hashes, aucune exécution GPU');raise SystemExit(0)
    check(a.out and not a.out.exists() and a.out.resolve().parent==job,'sortie neuve dans le dossier du banc')
    out=a.out.resolve()
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(root/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for l in (l1,l2):fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();snapshot(out/'gpu-before.csv');records=[]
        try:
            for w,h in [(16,16),(22,18),(34,26)]+([(960,540)] if a.real else []):
                for half in (True,False):
                    name=f'{w}x{h}-'+('half' if half else 'full');rec=out/name;rec.mkdir()
                    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-tfix-glue.') as t:
                        t=Path(t);folder=t/'fixture';raw=t/'out.f16';write(folder,w,h,half)
                        manifest=json.loads((folder/'manifest.json').read_text());dump(rec/'fixture.json',manifest)
                        argv=[str(job/'probe'),str(job),str(folder),str(raw),str(w),str(h),'half' if half else 'full'];dump(rec/'command.json',argv)
                        snapshot(rec/'gpu-before.csv')
                        env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','VK_DRIVER_FILES':'/usr/share/vulkan/icd.d/nvidia_icd.json',
                             'XDG_CACHE_HOME':str(t/'cache'),'__GL_SHADER_DISK_CACHE_PATH':str(t/'nv-cache')}
                        with (rec/'run.log').open('w') as f:code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=60).returncode
                        snapshot(rec/'gpu-after.csv')
                        got=digest(raw) if raw.exists() else None
                        result={'case':name,'exitcode':code,'output_sha256':got,'expected_sha256':manifest['sha256']['packed.ref.f16'],'exact':code==0 and got==manifest['sha256']['packed.ref.f16']}
                        dump(rec/'result.json',result);records.append(result);dump(out/'summary.json',{'records':records,'complete':False})
                        check(result['exact'],f'{name} hors oracle ; arrêt sans seconde tentative')
            dump(out/'summary.json',{'records':records,'complete':True,'timing':False})
        finally:snapshot(out/'gpu-after.csv')
