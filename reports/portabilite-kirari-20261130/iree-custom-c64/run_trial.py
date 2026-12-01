#!/usr/bin/env python3
"""One direct-vs-IREE C64 campaign. Gate first, separate reserved ABBA only if green."""

import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
from prepare import HERE, ROOT, ACT, STOCK, ORACLE, sha, need

Q=HERE/'gpu-quality-20261130'
P=HERE/'gpu-service-20261130'
PY=Path('/home/ta2b/.animejanai-tools/venv-gpu/bin/python')

def step(argv,log,timeout,env=None):
    with log.open('x') as out:
        p=subprocess.run(list(map(str,argv)),stdout=out,stderr=subprocess.STDOUT,timeout=timeout,env=env)
    need(p.returncode==0,f'exit {p.returncode}: {log}')

def main():
    need(len(sys.argv)==3 and sys.argv[1]=='--authorized-owner' and sys.argv[2] in ('quality','service'),'explicit owner reservation')
    phase=sys.argv[2];out=Q if phase=='quality' else P;need(not out.exists(),'fresh campaign')
    prep=HERE/'runner-receipt.json';r=json.loads(prep.read_text());raw=json.loads((HERE/'cpu-v2/receipt.json').read_text())
    for path,digest in {**r['files'],**raw['fixtures']}.items():need(sha(path)==digest,'changed fixture/binary '+path)
    need(sha(HERE/'cpu-v2/halo.spv')==raw['raw_shader_sha256'],'SPV exact')
    need(shutil.disk_usage(HERE).free>256*1024**2,'space guard')
    if phase=='service':
        prior=json.loads((Q/'summary.json').read_text())
        need(prior['all_pass'] and prior['runner_receipt_sha256']==sha(prep),'same prior quality receipt')
    locks=[Path('/run/user/1000/kirari-banc-zml-1000.lock'),ROOT/'build/chantier-nvidia/rtx.lock']
    fd=[];rows=[];reps=0 if phase=='quality' else 32
    arms=['direct','iree'] if phase=='quality' else ['direct','iree','iree','direct']
    telemetry=['nvidia-smi','--query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used','--format=csv']
    try:
        for l in locks:
            f=l.open('a');fd.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir()
        for i,arm in enumerate(arms):
            folder=out/f'{i}-{arm}';folder.mkdir()
            env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','XDG_CACHE_HOME':str(folder/'cache')}
            step(telemetry,folder/'gpu-before.csv',10)
            if arm=='direct':cmd=[HERE/'direct-runner','--authorized-owner',HERE/'cpu-v2/halo.spv',ACT,HERE/'packed-c1.bin',ORACLE,str(reps)]
            else:cmd=[PY,HERE/'iree_arm.py','--authorized-owner',str(reps)]
            try:step(cmd,folder/'run.log',45,env)
            finally:step(telemetry,folder/'gpu-after.csv',10)
            text=(folder/'run.log').read_text();need('PASS quality 33177600 codes exact x2, UUID RTX' in text,'missing exact quality guard')
            row={'arm':arm,'quality_passed':True,'log_sha256':sha(folder/'run.log')}
            if reps:
                need('PASS post-service exact' in text,'post service guard')
                samples=[float(x) for x in re.findall(r'^SERVICE_US ([0-9.eE+\-]+)$',text,re.M)]
                need(len(samples)==reps and all(math.isfinite(x) and x>0 for x in samples),'service samples')
                row.update(samples_us=samples,p50_us=float(np.median(samples)),p95_us=float(np.percentile(samples,95)),p99_us=float(np.percentile(samples,99)))
            rows.append(row)
    finally:
        for f in reversed(fd):f.close()
    report={'scope':'real C1 C64 FP16/HWC, same historical SPIR-V, all codes exact prior/post; no GPU timestamps',
            'phase':phase,'all_pass':len(rows)==len(arms),'runner_receipt_sha256':sha(prep),'arms':rows,
            'service_scope':'direct reusable command buffer submit+wait; IREE sync VM invocation with own output allocation; warmed resident inputs/weights; no transfers timed'}
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
