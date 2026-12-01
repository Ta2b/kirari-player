"""Confiance/mélange TFix privé : frontière FP16 explicite, mêmes gardes finales."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from cpu_contract import arithmetic,case_args,cases,job,validate_cases
import final_fixture as fixture
from run_quality import check,dump,root,snapshot

hashes={'rne_host':'61e922ed6ef2d196737a6a7b745a3d3c1abdc1aedbf6d0dd6aacae2b079739d2',
        'final_probe':'2e4558200eaa401e24a5cdd7f7251259262d2fb42b119b3cde1c6f10d4d6eb5c',
        'tfix_blend.spv':'64c04be147b89ca26e972188dbfa3d4de8567d9c4f9ee87f8a7e72faa8d45088',
        'tfix_conf.spv':'5f6c5f8dde1aa96697024ea6762ed7595067083526d44e7f97638d1823dad9df',
        'tfix_conf_full.spv':'cc43263c60ae641f3b1c89c79af496872a9061e1879f4d6ed5562de98f9759da',
        'tfix_half_out.spv':'90da2decf4fb0d322ce53bc386ba5a50d26cb391c2b260ad834c2a6d8418f323',
        'tfix_zone_seed.spv':'a3b75d1c3ce186738f216a8444a4c46e2ec70947bdd4b253ae276b536c98063d',
        'round_half_bits.glsl':'933a0dad322c21f61c4fe6974960042ea6fe9a8777c155845ebcd7fd95a03efa'}
oracle_sha='59b308aba8df6b3d6597d8d406d99c0183afc6c4392e66bb94af716cbfedb606'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def cpu():
    for n,h in hashes.items():check(sha(job/n)==h,'artéfact prototype modifié')
    check(sha(job.parent/'final_fixture.py')==oracle_sha,'oracle altéré')
    for n in ('tfix_half_out.spv','tfix_zone_seed.spv'):check(sha(job.parent/n)==hashes[n],'ancien shader différent')
    for n in ('tfix_conf_full.spv','tfix_conf.spv','tfix_blend.spv'):
        subprocess.run(['spirv-val','--target-env','vulkan1.2',str(job/n)],check=True)
        dis=subprocess.check_output(['spirv-dis',str(job/n)],text=True)
        check(re.findall(r'OpCapability (\w+)',dis)==['Shader'],'nouvelle capacité GPU')
        fn=dis.split('%round_half_f1_ = OpFunction',1)[1].split('OpFunctionEnd',1)[0]
        check('OpBitcast %uint' in fn and 'OpBitcast %float' in fn and 'OpShiftRightLogical' in fn and
              'PackHalf2x16' not in fn and 'UnpackHalf2x16' not in fn and not re.search(r'OpF(?:Add|Mul|Sub|Div)',fn),
              'helper RNE n’est plus entier')
    tested=arithmetic();rows=validate_cases();previous=job.parent/'gpu-final-authorized-v1'
    for row in rows:
        w,h,mode,abi,stage,kind=row['case'];p=previous/f'{w}x{h}-{mode}-{abi}-{stage}-{kind}'/'fixture.json'
        if p.exists():check(json.loads(p.read_text())['sha256']==row['sha256'],'ancienne fixture altérée')
    return {'hashes':hashes,'oracle_sha':oracle_sha,'arithmetics':tested,'cases':rows,'gpu':False,
            'scope':'RNE explicite ; guard exact confiance+held/cut, motion RGB <=1 ULP inchangé'}


def run(out,contract,full_matrix):
    check(out.parent==job and not out.exists(),'sortie neuve locale')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(root/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for l in (l1,l2):fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();dump(out/'contract.json',contract);snapshot(out/'gpu-before.csv');records=[]
        try:
            for case,proof in zip(cases,contract['cases']):
                w,h,half,native,stage,kind=case
                if not full_matrix and (w,h,half,native)!=(22,18,True,False):continue
                mode='half' if half else 'full';abi='native' if native else 'planar';name=f'{w}x{h}-{mode}-{abi}-{stage}-{kind}';rec=out/name;rec.mkdir()
                with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-tfix-final-rne.') as t:
                    t=Path(t);folder=t/'fixture';raw=t/'out.f16';fixture.save(folder,*case)
                    m=json.loads((folder/'manifest.json').read_text());check(m['sha256']==proof['sha256'],'fixture différente');dump(rec/'fixture.json',m)
                    argv=[str(job/'final_probe'),str(job),str(folder),str(raw),*case_args(*case)];dump(rec/'command.json',argv)
                    env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','VK_DRIVER_FILES':'/usr/share/vulkan/icd.d/nvidia_icd.json',
                         'XDG_CACHE_HOME':str(t/'cache'),'__GL_SHADER_DISK_CACHE_PATH':str(t/'nv-cache')}
                    snapshot(rec/'gpu-before.csv')
                    with (rec/'run.log').open('x') as f:
                        try:code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=60).returncode
                        except subprocess.TimeoutExpired:code=124;f.write('\nTIMEOUT 60s\n')
                    snapshot(rec/'gpu-after.csv');got=sha(raw) if raw.exists() else None;want=m['sha256']['final.ref.f16']
                    q=re.search(r'codes\s+(\d+)\s+different\s+(\d+)\s+max_ulp_motion_output\s+(\d+)\s+breaches\s+(\d+)',(rec/'run.log').read_text())
                    values=list(map(int,q.groups())) if q else [];motion=stage=='blend' and kind=='motion'
                    valid=bool(code==0 and raw.exists() and raw.stat().st_size==2*m['zone_and_output_codes'] and values and values[3]==0 and values[0]==m['zone_and_output_codes'] and (values[2]<=1 if motion else got==want))
                    if (not valid or got!=want) and raw.exists() and raw.stat().st_size<=20*1024**2:shutil.copyfile(raw,rec/'different-output.f16')
                    result={'case':name,'exitcode':code,'output_sha256':got,'expected_sha256':want,'pass':valid,'exact':got==want,'metrics':values}
                    dump(rec/'result.json',result);records.append(result);dump(out/'summary.json',{'records':records,'complete':False})
                    check(valid,f'{name} hors porte ; arrêt sans reroll')
            dump(out/'summary.json',{'records':records,'complete':True,'timing':False})
        finally:snapshot(out/'gpu-after.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--full-matrix',action='store_true');a=p.parse_args()
    c=cpu()
    if not a.local_authorized:print(json.dumps(c,indent=2));raise SystemExit(0)
    check(a.out is not None,'--out requis');run(a.out.resolve(),c,a.full_matrix)
