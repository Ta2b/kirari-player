"""Sonde d'attribution, pas un second verdict de parité. GPU seulement sur nouvelle réservation."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

import blocks_fixture as fixture
from run_blocks_quality import hashes
from run_quality import check,dump,root,snapshot

job=Path(__file__).resolve().parent
prior=job/'gpu-blocks-authorized-v1/22x18-half-planar-x2'
expected_bad='994471e142f78c32a5bab1e34b1f151d74f213bef72a9f31972e87b609db3373'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def contract():
    for n,h in hashes.items():check(sha(job/n)==h,'shader/hôte original changé')
    record=json.loads((prior/'result.json').read_text());manifest=json.loads((prior/'fixture.json').read_text())
    check(record['exitcode']==1 and not record['exact'] and record['output_sha256']==expected_bad,'résultat négatif changé')
    s,p,z,r,_=fixture.fixture(22,18,True,False,2)
    files={n:hashlib.sha256(v.tobytes()).hexdigest() for n,v in [('shape.u32',s),('packs.f16',p),('zone.f16',z),('zone.ref.f16',r)]}
    check(files==manifest['sha256'],'fixture originale différente')
    return {'artifact_hashes':hashes,'fixture_sha256':files,'prior':record,'gpu_expected_bad':expected_bad,
            'scope':'attribution seulement, jamais réadmission du banc original'},s,r


def analyze(raw,s,ref):
    actual=np.fromfile(raw,dtype='<u2');check(actual.shape==ref.shape,'taille sortie différente')
    ids=np.flatnonzero(actual!=ref);off=int(s[6]);w,h=int(s[12]),int(s[15]);span=26*w*h
    positions=[];channels={};outside=0;max_abs=0.0
    for i in ids:
        i=int(i);row={'offset_u16':i,'reference':int(ref[i]),'actual':int(actual[i])}
        if off<=i<off+6*span:
            p=i-off;k=p//span;c=(p%span)//(w*h);y=(p%(w*h))//w;x=p%w
            row.update(support=k,channel=c,y=y,x=x);channels[str(c)]=channels.get(str(c),0)+1
            a=float(actual[i:i+1].view('<f2')[0]);b=float(ref[i:i+1].view('<f2')[0]);row['actual_value']=a;row['reference_value']=b
            if np.isfinite(a) and np.isfinite(b):max_abs=max(max_abs,abs(a-b))
        else:outside+=1
        positions.append(row)
    return {'actual_sha256':sha(raw),'same_as_original_red':sha(raw)==expected_bad,'codes':int(actual.size),
            'bad_codes':len(positions),'outside_x2':outside,'channels':channels,'max_abs_inside':max_abs,'positions':positions}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    c,s,ref=contract()
    if not a.local_authorized:print(json.dumps(c,indent=2));raise SystemExit(0)
    check(a.out and a.out.resolve().parent==job and not a.out.exists(),'sortie neuve locale')
    out=a.out.resolve()
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(root/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for lock in (l1,l2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();dump(out/'contract.json',c);snapshot(out/'gpu-before.csv')
        try:
            with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-tfix-blocks-attribution.') as t:
                t=Path(t);folder=t/'fixture';fixture.save(folder,22,18,True,False,2)
                check(json.loads((folder/'manifest.json').read_text())['sha256']==c['fixture_sha256'],'fixture modifiée')
                raw=out/'actual.f16';argv=[str(job/'blocks_probe'),str(job),str(folder),str(raw),'22','18','half','planar','2'];dump(out/'command.json',argv)
                env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','VK_DRIVER_FILES':'/usr/share/vulkan/icd.d/nvidia_icd.json',
                     'XDG_CACHE_HOME':str(t/'cache'),'__GL_SHADER_DISK_CACHE_PATH':str(t/'nv-cache')}
                with (out/'run.log').open('x') as f:
                    try:rc=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=60).returncode
                    except subprocess.TimeoutExpired:rc=124;f.write('\nTIMEOUT 60s\n')
                check(raw.is_file(),'aucune donnée brute de diagnostic')
                result=analyze(raw,s,ref);result['exitcode']=rc;result['qualified']=False;dump(out/'analysis.json',result)
                print(json.dumps({k:v for k,v in result.items() if k!='positions'}),flush=True)
        finally:snapshot(out/'gpu-after.csv')
