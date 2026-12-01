#!/usr/bin/env python3
"""One fixed pool qualification, then optionally separate ABBA Vulkan service/ GPU timing."""

import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from probe import HERE, ROOT, sha

Q=HERE/'gpu-pool-quality-20261130'
P=HERE/'gpu-pool-service-20261130'

def need(ok,msg):
    if not ok:raise RuntimeError(msg)

def step(argv,log,timeout,env=None):
    with log.open('x') as out:
        p=subprocess.run(list(map(str,argv)),stdout=out,stderr=subprocess.STDOUT,timeout=timeout,env=env)
    need(p.returncode==0,f'exit {p.returncode}: {log}')

def main():
    need(len(sys.argv)==3 and sys.argv[1]=='--authorized-owner' and sys.argv[2] in ('quality','service'),'explicit owner reservation')
    phase=sys.argv[2];out=Q if phase=='quality' else P;need(not out.exists(),'fresh campaign')
    pre=HERE/'runner-cpu-v1/receipt.json';r=json.loads(pre.read_text());fixtures=json.loads((HERE/'fixtures/receipt.json').read_text())
    for path,digest in r['files'].items():need(sha(path)==digest,'changed asset '+path)
    for f in fixtures.values():need(sha(f['input'])==f['input_sha256'] and sha(f['oracle'])==f['oracle_sha256'],'fixture SHA')
    if phase=='service':
        b=json.loads((Q/'summary.json').read_text());need(b['all_pass'] and b['preflight_sha256']==sha(pre),'prior exact quality required')
    arms=[('odd','cuda'),('odd','mlir'),('real','cuda'),('real','glsl'),('real','mlir')] if phase=='quality' else [('real',a) for a in ('glsl','mlir','mlir','glsl')]
    locks=[Path('/run/user/1000/kirari-banc-zml-1000.lock'),ROOT/'build/chantier-nvidia/rtx.lock'];fds=[];rows=[]
    telemetry=['nvidia-smi','--query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used','--format=csv']
    try:
        for path in locks:
            f=path.open('a');fds.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir()
        for i,(case,arm) in enumerate(arms):
            folder=out/f'{i}-{case}-{arm}';folder.mkdir();f=fixtures[case];_,h,w=f['shape']
            env={**os.environ,'XDG_CACHE_HOME':str(folder/'cache')}
            step(telemetry,folder/'gpu-before.csv',10)
            if arm=='cuda':cmd=[r['bins']['cuda'],'--authorized-owner',f['input'],f['oracle'],w,h,'0']
            else:cmd=[r['bins']['vk'],'--authorized-owner',arm,r['shaders'][f'{arm}-{case}'],f['input'],f['oracle'],w,h,'0' if phase=='quality' else '32']
            try:step(cmd,folder/'run.log',45,env)
            finally:step(telemetry,folder/'gpu-after.csv',10)
            text=(folder/'run.log').read_text();need(f"PASS quality {f['elements']} codes exact x2, UUID RTX" in text,'quality guard missing')
            row={'case':case,'arm':arm,'quality_passed':True,'log_sha256':sha(folder/'run.log')}
            if phase=='service':
                need('PASS post-service exact' in text,'post guard')
                for tag in ('SERVICE_US','GPU_US'):
                    s=[float(x) for x in re.findall(r'^'+tag+r' ([0-9.eE+\-]+)$',text,re.M)]
                    need(len(s)==32 and all(math.isfinite(x)and x>0 for x in s),'32 bounded times')
                    row[tag]={'samples':s,'p50':float(np.median(s)),'p95':float(np.percentile(s,95)),'p99':float(np.percentile(s,99))}
            rows.append(row)
    finally:
        for f in reversed(fds):f.close()
    report={'scope':'manual MLIR pool lowering, true CUDA source + existing GLSL on real frame; no automatic CUDA→MLIR',
            'phase':phase,'all_pass':len(rows)==len(arms),'preflight_sha256':sha(pre),'arms':rows}
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
