"""Qualité confiance/mélange TFix, CPU par défaut, GPU exclu sans créneau."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
import re

from final_fixture import save
from fixture import digest,job
from run_quality import check,dump,root,snapshot

hashes={'tfix_conf_full.spv':'29b491750941487a8e2d38679bf3d1e0a62c35fc59f4fc45938e9a1c8c3810cf',
        'tfix_conf.spv':'4aa56638a3feb4d10ac797988cf8397e22d6351cd679e11508303b3f5cc24f7e',
        'tfix_blend.spv':'e5a58f209a9cc8bf2e731210517a8d83f9d6b3847e8e671b12461816568148c8',
        'tfix_half_out.spv':'90da2decf4fb0d322ce53bc386ba5a50d26cb391c2b260ad834c2a6d8418f323',
        'tfix_zone_seed.spv':'a3b75d1c3ce186738f216a8444a4c46e2ec70947bdd4b253ae276b536c98063d',
        'final_probe':'57ac8c6e7750e17bdbb61585cc56c696fa5460cf0222f7e48fa246ef25976f83'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',type=Path)
    p.add_argument('--full-matrix',action='store_true');a=p.parse_args()
    for n,h in hashes.items():check(digest(job/n)==h,'module/hôte modifié')
    if not a.local_authorized:
        check(not a.full_matrix,'créneau requis');print('CPU PASS : six hashes, aucun GPU');raise SystemExit(0)
    check(a.out and not a.out.exists() and a.out.resolve().parent==job,'sortie neuve dans dossier du banc')
    out=a.out.resolve()
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(root/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for l in (l1,l2):fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();snapshot(out/'gpu-before.csv');records=[]
        try:
            shapes=((22,18),(34,26)) if a.full_matrix else ((22,18),)
            for w,h in shapes:
                for half in ((True,False) if a.full_matrix else (True,)):
                    for native in ((False,True) if a.full_matrix else (False,)):
                        for stage in ('conf','blend'):
                            for kind in ('held','cut','motion'):
                                mode='half' if half else 'full';abi='native' if native else 'planar'
                                name=f'{w}x{h}-{mode}-{abi}-{stage}-{kind}';rec=out/name;rec.mkdir()
                                with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-tfix-final.') as t:
                                    t=Path(t);folder=t/'fixture';raw=t/'out.f16';save(folder,w,h,half,native,stage,kind)
                                    m=json.loads((folder/'manifest.json').read_text());dump(rec/'fixture.json',m)
                                    argv=[str(job/'final_probe'),str(job),str(folder),str(raw),str(w),str(h),mode,abi,stage,kind];dump(rec/'command.json',argv)
                                    snapshot(rec/'gpu-before.csv')
                                    env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','VK_DRIVER_FILES':'/usr/share/vulkan/icd.d/nvidia_icd.json',
                                         'XDG_CACHE_HOME':str(t/'cache'),'__GL_SHADER_DISK_CACHE_PATH':str(t/'nv-cache')}
                                    with (rec/'run.log').open('w') as f:code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=60).returncode
                                    snapshot(rec/'gpu-after.csv');got=digest(raw) if raw.exists() else None;want=m['sha256']['final.ref.f16']
                                    q=re.search(r'codes\s+(\d+)\s+different\s+(\d+)\s+max_ulp_motion_output\s+(\d+)\s+breaches\s+(\d+)',(rec/'run.log').read_text())
                                    values=list(map(int,q.groups())) if q else []
                                    motion=stage=='blend' and kind=='motion'
                                    valid=bool(code==0 and raw.exists() and raw.stat().st_size==2*m['zone_and_output_codes'] and values and values[3]==0 and values[0]==m['zone_and_output_codes'] and (values[2]<=1 if motion else got==want))
                                    result={'case':name,'exitcode':code,'output_sha256':got,'expected_sha256':want,'pass':valid,'exact':got==want,'metrics':values}
                                    dump(rec/'result.json',result);records.append(result);dump(out/'summary.json',{'records':records,'complete':False});check(valid,f'{name} hors porte ; arrêt sans reroll')
            dump(out/'summary.json',{'records':records,'complete':True,'timing':False})
        finally:snapshot(out/'gpu-after.csv')
