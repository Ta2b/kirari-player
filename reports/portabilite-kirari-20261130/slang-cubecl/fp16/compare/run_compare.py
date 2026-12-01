"""Qualité puis diagnostic CoopMat HWC FP16, mêmes oracle et timestamps. GPU sur créneau seulement."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from prepare import job,root,modes,shapes,sha,dump,fixture

uuid='GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31'
driver='620.70.06'
def check(ok,why):
    if not ok:raise ValueError(why)
def snapshot(path):
    output=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=uuid,name,driver_version,temperature.gpu,power.draw,utilization.gpu,clocks.sm,memory.used','--format=csv'],text=True)
    check(uuid in output and driver in output,'RTX/pilote')
    path.write_text(output);return next(csv.DictReader(output.splitlines(),skipinitialspace=True))
def plan():
    p=json.loads((job/'shader-plan.json').read_text())['arms']
    for spec in p.values():
        for a in spec['arms'].values():
            check(sha(a['shader'])==a['shader_sha256'],'module modifié')
            if 'source_shader' in a:check(sha(a['source_shader'])==a['source_sha256'],'base GLSL modifiée')
    return p
def run(spec,variant,folder,out,reps):
    out.mkdir();a=spec['arms'][variant]
    before=snapshot(out/'gpu-before.csv')
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-coopmat-run.') as d:
        raw=Path(d)/'out.f16'
        argv=[str(job/'compare'),variant,spec['mode'],a['shader'],str(folder),str(raw),str(spec['width']),str(spec['height']),str(spec['channels']),str(reps)]
        dump(out/'command.json',argv)
        env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','CUDA_VISIBLE_DEVICES':'',
             'XDG_CACHE_HOME':str(Path(d)/'xdg-cache'),'__GL_SHADER_DISK_CACHE_PATH':str(Path(d)/'nv-cache')}
        with (out/'run.log').open('w') as f:subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=60,check=True)
        expected=folder/('rife.ref.f16' if spec['mode'].startswith('rife') else 'span.ref.f16')
        check(sha(raw)==sha(expected),'sortie non exacte après exécution')
        log=(out/'run.log').read_text();samples=[float(x) for x in re.findall(r'^gpu_us_[12]\s+([0-9.eE+\-]+)$',log,re.M)]
        check(len(samples)==reps*2 and (not samples or np.isfinite(samples).all() and min(samples)>0),'timestamps incomplets/non finis')
        result={'mode':spec['mode'],'shape':[spec['height'],spec['width'],spec['channels']],'variant':variant,
                'output_sha256':sha(raw),'fixture_sha256':sha(folder/'manifest.json'),'shader_sha256':a['shader_sha256'],
                'exact':True,'gpu_us':samples,'before':before,'after':snapshot(out/'gpu-after.csv')}
        if samples:result.update(p50_us=float(np.quantile(samples,.5)),p95_us=float(np.quantile(samples,.95)))
        dump(out/'result.json',result)
        print(spec['mode'],variant,spec['width'],spec['height'],'exact',result.get('p50_us','quality'),flush=True)
        return result
def prepare(folder,c,shape):
    fixture(folder,c,shape);m=json.loads((folder/'manifest.json').read_text())
    for n,d in m['sha256'].items():check(sha(folder/n)==d,'fixture altérée')
    return m

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true')
    p.add_argument('--out',type=Path);p.add_argument('--mode',choices=modes,action='append');p.add_argument('--measure',action='store_true')
    a=p.parse_args();specs=plan();selection=a.mode or list(modes)
    if not a.local_authorized:
        check(not a.measure,'timing sur créneau seulement');print('CPU PASS',len(specs),'contrats et SHA ; aucun GPU');raise SystemExit(0)
    check(a.out and not a.out.exists() and a.out.resolve().parent==job,'sorties neuves du banc')
    check(not a.measure or len(selection)==1,'mesure réaliste une forme/mode par créneau')
    out=a.out.resolve()
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(root/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for lock in (l1,l2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();snapshot(out/'gpu-before.csv');quality=[];timed=[]
        try:
            for mode in selection:
                c=modes[mode][0];d=out/mode;d.mkdir()
                with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-coopmat-fixture.') as s:
                    folder=Path(s)/'tiny';proof=prepare(folder,c,'tiny');dump(d/'tiny-fixture.json',proof)
                    for arm in ('slang-reference','slang-halo','glsl-default','glsl-halo'):
                        quality.append(run(specs[f'{mode}-tiny'],arm,folder,d/f'tiny-{arm}',0))
                    if a.measure:
                        folder=Path(s)/'real';proof=prepare(folder,c,'real');dump(d/'real-fixture.json',proof)
                        # Ordre palindrome préfixé ; pas de choix de meilleur sous charge.
                        for i,arm in enumerate(('slang-halo','glsl-halo','glsl-default','glsl-default','glsl-halo','slang-halo')):
                            timed.append(run(specs[f'{mode}-real'],arm,folder,d/f'{i:02}-{arm}',8))
            summary={'quality_runs':quality,'timed_runs':timed,'complete':True,'diagnostic_only':True,'statistics':{}}
            for arm in ('slang-halo','glsl-halo','glsl-default'):
                values=[v for r in timed if r['variant']==arm for v in r['gpu_us']]
                if values:summary['statistics'][arm]={'n':len(values),'p50_us':float(np.quantile(values,.5)),
                   'p95_us':float(np.quantile(values,.95)),'per_run_p50_us':[r['p50_us'] for r in timed if r['variant']==arm]}
            dump(out/'summary.json',summary)
        finally:snapshot(out/'gpu-after.csv')
