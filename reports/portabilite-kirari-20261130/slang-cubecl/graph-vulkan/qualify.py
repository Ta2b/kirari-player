"""Témoin du moteur Vulkan Kirari sur ONNX et oracles communs ; CPU par défaut."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

job=Path(__file__).resolve().parent
common=job.parents[1];root=common.parents[1]
sys.path.insert(0,str(common))
import fixture_oracle as shared

cases={c['id']:c for c in json.loads((common/'fixtures.json').read_text())['cases']}
refs={r['id']:r for r in map(json.loads,(common/'reference-cpu.jsonl').read_text().splitlines())}
uuid='GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31'
driver='620.70.06'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(ok,why):
    if not ok:raise ValueError(why)
def dump(p,value):Path(p).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def plan(case):
    shared.authenticate(case)
    cmd=[str(job/'vkgraph'),'plan',case['id'],str(root/case['path']),case['sha256']]
    return subprocess.check_output(cmd,text=True)
def snapshot(out):
    s=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=uuid,name,driver_version,temperature.gpu,power.draw,utilization.gpu,memory.used','--format=csv'],text=True)
    check(uuid in s and driver in s,'RTX/pilote');Path(out).write_text(s)
    return float(next(csv.DictReader(s.splitlines(),skipinitialspace=True))['utilization.gpu [%]'].split()[0])
def metrics(out,reference):
    candidate=np.fromfile(out,dtype='<f2');want=np.fromfile(reference,dtype='<f4')
    check(candidate.size==want.size and np.isfinite(candidate).all() and np.isfinite(want).all(),'sortie FP16 non finie ou longueur')
    delta=np.abs(candidate.astype(np.float64)-want)
    return {'elements':int(candidate.size),'finite':True,'max_abs':float(np.max(delta)),
            'rms':float(np.sqrt(np.mean(delta**2))), 'p99_abs':float(np.quantile(delta,.99))}
def one(case,out,tuned,measure):
    out.mkdir();ref=refs[case['id']];model,name=shared.authenticate(case)
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-vkgraph.') as scratch:
        p=Path(scratch);result=shared.oracle(case,model,name,p)
        check(result['input_sha256']==ref['input_sha256'] and result['outputs_f32']==[
          {**d,'shape':tuple(d['shape'])} for d in ref['outputs_f32']], 'oracle commun différent')
        source=p/(case['id']+'.input.f16');oracle=p/(case['id']+'.output0.f32')
        check(sha(source)==ref['input_sha256'] and sha(oracle)==ref['outputs_f32'][0]['sha256'],'fichiers oracle différents')
        env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
             'CUDA_VISIBLE_DEVICES':'','XDG_CACHE_HOME':str(p/'xdg-cache'),'__GL_SHADER_DISK_CACHE_PATH':str(p/'nv-cache')}
        cache=p/'kirari-cache';mode='autotune' if tuned else 'fixed'
        base=[str(job/'vkgraph'),'run',case['id'],str(root/case['path']),case['sha256'],str(cache),str(source)]
        quality=p/'quality.f16';argv=base+[str(quality),mode,'0'];dump(out/'quality-command.json',argv)
        with (out/'quality.log').open('w') as f:subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=150,check=True)
        report={'fixture':case['id'],'mode':mode,'binary_sha256':sha(job/'vkgraph'),'model_sha256':case['sha256'],
                'input_sha256':sha(source),'oracle_sha256':sha(oracle),'output_sha256':sha(quality),
                'precision':'FP16 NCHW; accumulations selon shaders réellement sélectionnés',
                'quality':metrics(quality,oracle),'activation_admission_defined':False}
        if measure:
            # Nouvelle charge chaude du même artefact, mais pas de chrono si la première sortie diffère.
            service=p/'service.f16';argv=base+[str(service),mode,'10',str(quality)];dump(out/'service-command.json',argv)
            with (out/'service.log').open('w') as f:subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=150,check=True)
            check(sha(service)==sha(quality),'sortie service différente')
            rows=list(csv.DictReader(Path(str(service)+'.times.csv').open()));times=[float(x['service_ms']) for x in rows]
            check(len(times)==10 and np.isfinite(times).all() and min(times)>0,'chrono invalide')
            (out/'service.csv').write_text(Path(str(service)+'.times.csv').read_text())
            report['service_ms']={'samples':times,'p50':float(np.quantile(times,.5)),'p95':float(np.quantile(times,.95)),
                                  'p99':float(np.quantile(times,.99)),'warmups':3,'scope':'hôte enqueue/flush/wait jusqu’à fin GPU, E/S résidentes'}
        dump(out/'receipt.json',report)
        print(case['id'],report['quality'],'service',report.get('service_ms',{}).get('p50'),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=cases,action='append');parser.add_argument('--local-authorized',action='store_true')
    parser.add_argument('--out',type=Path);parser.add_argument('--measure',action='store_true');parser.add_argument('--autotune',action='store_true')
    a=parser.parse_args();selection=a.case or list(cases)
    if not a.local_authorized:
        check(not a.measure and not a.autotune,'pas de GPU par défaut')
        for k in selection:print(k,plan(cases[k]))
        sys.exit(0)
    check(a.out is not None and a.out.resolve().parent==job and not a.out.exists(),'sorties neuves du banc')
    out=a.out.resolve()
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as x,(root/'build/chantier-nvidia/rtx.lock').open('rb') as y:
        for lock in (x,y):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();util=snapshot(out/'gpu-before.csv')
        check(not a.autotune or util<=5,'autotuning interdit sous bureau actif (prévol)')
        try:
            for k in selection:one(cases[k],out/k,a.autotune,a.measure)
        finally:snapshot(out/'gpu-after.csv')
