"""Vulkan qualité X0/X1/X2, CPU par défaut. GPU exclusivement sur créneau."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile

from blocks_fixture import save
from fixture import digest, job
from run_quality import check, dump, root, snapshot

hashes={'tfix_first.spv':'892a3e9c226f1d3f2fab9c75abcf12bac02189a04e2e5247d40e0b1afaecc635',
        'tfix_glue.spv':'956b762f736862168e0f940ae4dcb14793b37f5a252cca9aa938b0cb2b053c19',
        'tfix_zone_seed.spv':'a3b75d1c3ce186738f216a8444a4c46e2ec70947bdd4b253ae276b536c98063d',
        'blocks_probe':'1656e4dbbefdb47ce841abd41642ced8504dc62b6b37ebd49dbf2e1fdbcdc23f'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true')
    p.add_argument('--out',type=Path);p.add_argument('--full-matrix',action='store_true');a=p.parse_args()
    for n,h in hashes.items():check(digest(job/n)==h,'module/hôte modifié')
    if not a.local_authorized:
        check(not a.full_matrix,'créneau requis');print('CPU PASS : quatre hashes, aucun GPU');raise SystemExit(0)
    check(a.out and not a.out.exists() and a.out.resolve().parent==job,'sortie neuve dans dossier du banc')
    out=a.out.resolve()
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(root/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for l in (l1,l2):fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();snapshot(out/'gpu-before.csv');records=[]
        try:
            shapes=((22,18),(34,26),(64,48)) if a.full_matrix else ((22,18),(34,26))
            for w,h in shapes:
                for half in ((True,False) if a.full_matrix else (True,)):
                    for native in ((False,True) if a.full_matrix else (False,)):
                        for stage in (0,1,2):
                            mode='half' if half else 'full';abi='native' if native else 'planar'
                            name=f'{w}x{h}-{mode}-{abi}-x{stage}';rec=out/name;rec.mkdir()
                            with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-tfix-blocks.') as t:
                                t=Path(t);folder=t/'fixture';raw=t/'out.f16';save(folder,w,h,half,native,stage)
                                m=json.loads((folder/'manifest.json').read_text());dump(rec/'fixture.json',m)
                                argv=[str(job/'blocks_probe'),str(job),str(folder),str(raw),str(w),str(h),mode,abi,str(stage)];dump(rec/'command.json',argv)
                                snapshot(rec/'gpu-before.csv')
                                env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','VK_DRIVER_FILES':'/usr/share/vulkan/icd.d/nvidia_icd.json',
                                     'XDG_CACHE_HOME':str(t/'cache'),'__GL_SHADER_DISK_CACHE_PATH':str(t/'nv-cache')}
                                with (rec/'run.log').open('w') as f:code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=60).returncode
                                snapshot(rec/'gpu-after.csv');got=digest(raw) if raw.exists() else None
                                result={'case':name,'exitcode':code,'output_sha256':got,'expected_sha256':m['sha256']['zone.ref.f16'],
                                        'exact':code==0 and got==m['sha256']['zone.ref.f16']}
                                dump(rec/'result.json',result);records.append(result);dump(out/'summary.json',{'records':records,'complete':False})
                                check(result['exact'],f'{name} hors oracle ; arrêt sans reroll')
            dump(out/'summary.json',{'records':records,'complete':True,'timing':False})
        finally:snapshot(out/'gpu-after.csv')
