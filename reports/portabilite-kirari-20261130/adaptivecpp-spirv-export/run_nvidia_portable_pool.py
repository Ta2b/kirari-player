#!/usr/bin/env python3
"""One balanced RTX comparison: original CUDA RC11 and three portable shaders."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / 'build/chantier-nvidia/portable-syclomatic-pool-20261130/adaptive-vulkan-ce-v1'
LOGICAL = WORK / 'logical-descriptor-v1'
FIXTURE = WORK / 'four-way-common-fixture-v1'
PRE = HERE / 'nvidia-portable-pool-preflight-v1.json'
NATIVE = ROOT / 'research_notes/Automatisation du portage Kirari/translation-probe/cubin-preflight.json'
LOCKS = [Path('/run/user/1000/kirari-banc-zml-1000.lock'), ROOT / 'build/chantier-nvidia/rtx.lock']
ORDER = ('cuda','sycl','slang','mlir','mlir','slang','sycl','cuda',
         'sycl','cuda','mlir','slang','slang','mlir','cuda','sycl')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def need(condition, why):
    if not condition:
        raise RuntimeError(why)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n')


def item(path, expected=None):
    path = Path(path).resolve()
    digest = sha(path)
    need(expected is None or expected == digest, 'SHA changed: ' + str(path))
    return {'path': str(path), 'sha256': digest, 'bytes': path.stat().st_size}


def exact(record):
    return item(record['path'], record['sha256'])


def prepare():
    need(not PRE.exists() and not FIXTURE.exists(), 'fresh CPU preflight')
    b = read(HERE / 'bda-preflight-v1.json')
    s = read(HERE / 'slang-control-preflight-v1.json')
    m = read(HERE / 'mlir-control-preflight-v1.json')
    c = read(NATIVE)
    f = b['fixtures']['960x540-half']
    original = Path(f['folder'])
    ref = exact(f['runtime_ref']['native'])
    n = m['fixture_prefix_bytes']
    need(n == 12_441_600, 'exact 3×1080×1920 FP16 prefix')
    FIXTURE.mkdir()
    with (original / 'input.f16').open('rb') as src, (FIXTURE / 'input.f16').open('xb') as out:
        out.write(src.read(n))
    need(sha(FIXTURE / 'input.f16') == m['fixture_prefix_sha256'], 'prior MLIR common prefix')
    for name in ('shape.u32', 'pool.ref.f16'):
        shutil.copyfile(original / name, FIXTURE / name)
    need(sha(FIXTURE / 'pool.ref.f16') == ref['sha256'], 'oracle independent + SYCL exact')
    arms = {
        'cuda': {'mode':'cuda','binary':item(HERE/'pool-cuda-native-comparable'),
                 'shader':exact(c['resources']['native']['cubin'])},
        'sycl': {'mode':'main','binary':item(LOGICAL/'pool-logical-vk','1b41b7b73973daa56b43ec780456da4aafd3938d90d875fb5957bf23435ad264'),
                 'shader':item(LOGICAL/'logical-main-reflected.spv','b57c6dcd7b3d7f0134e4277de3e743e387c4077126755dc92b5654915f51603f')},
        'slang': {'mode':'slang','binary':exact(s['binary']),'shader':exact(s['shader'])},
        'mlir': {'mode':'mlir','binary':exact(m['files']['mlir']['binary']),'shader':exact(m['mlir_shader'])},
    }
    for arm in ('sycl','slang','mlir'):
        subprocess.run(['spirv-val','--target-env','vulkan1.2',arms[arm]['shader']['path']],check=True,timeout=10)
    write(PRE, {'scope':'source RC11 pool CUDA exact cubin vs logical SYCL, exact Slang, fixed real-shape MLIR; common input prefix, oracle, GPU/service loops; no runtime SYCL on dispatch',
        'gpu':False,'fixture':{p.name:item(p) for p in FIXTURE.iterdir()},'runtime_ref':ref,'arms':arms,
        'native_resource_receipt':item(NATIVE),'order':ORDER,'warmup':5,'samples_per_block':32,'blocks_per_arm':4,
        'cuda_vulkan_timestamp_domains_differ':True})
    print('CPU preflight PASS 4 arms, same fixture', sha(FIXTURE/'input.f16'))


def stats(samples):
    return {'samples':samples,'p50':float(np.percentile(samples,50)), 'p95':float(np.percentile(samples,95)),
            'p99':float(np.percentile(samples,99))}


def run(phase):
    p = read(PRE)
    for r in p['fixture'].values(): exact(r)
    exact(p['runtime_ref']); exact(p['native_resource_receipt'])
    for r in p['arms'].values(): exact(r['shader']); exact(r['binary'])
    quality = HERE / 'nvidia-portable-pool-quality-v1'
    result = quality if phase == 'quality' else HERE / 'nvidia-portable-pool-bench-v1'
    need(not result.exists(), 'no reroll')
    if phase == 'bench':
        q=read(quality/'summary.json');need(q['complete'] and q['preflight_sha256']==sha(PRE),'4/4 quality preflight first')
    arms = tuple(p['arms']) if phase=='quality' else tuple(p['order'])
    samples = {a:{'GPU_US':[],'SERVICE_US':[]} for a in p['arms']}
    rows=[]
    telemetry=['nvidia-smi','--query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used','--format=csv']
    env={k:v for k,v in os.environ.items() if k not in ('LD_PRELOAD','LD_AUDIT') and not k.startswith('KIRARI_AB_')}
    with LOCKS[0].open('rb') as a, LOCKS[1].open('rb') as b:
        for lock in (a,b): fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result.mkdir()
        try:
            for i,arm in enumerate(arms):
                d=result/f'{i}-{arm}';d.mkdir();r=p['arms'][arm];args=[r['binary']['path'],'--authorized-owner',r['mode'],r['shader']['path'],str(FIXTURE),p['runtime_ref']['path'],phase]
                write(d/'command.json',args)
                with (d/'before.csv').open('x') as out: subprocess.run(telemetry,stdout=out,check=True,timeout=10)
                with (d/'run.log').open('x') as out: rc=subprocess.run(args,env=env,stdout=out,stderr=subprocess.STDOUT,timeout=90).returncode
                with (d/'after.csv').open('x') as out: subprocess.run(telemetry,stdout=out,check=True,timeout=10)
                text=(d/'run.log').read_text();row={'arm':arm,'exit':rc,'quality_pass':rc==0 and 'PASS quality 1555200 codes exact x2, both boundaries + source unchanged, UUID RTX' in text,'log_sha256':sha(d/'run.log')}
                rows.append(row);need(row['quality_pass'],'quality fail '+str(d))
                if phase=='bench':
                    need('PASS post-service CPU/SYCL exact and guards' in text,'post guard '+str(d))
                    for tag in ('GPU_US','SERVICE_US'):
                        vals=[float(v) for v in re.findall(r'^'+tag+r' ([0-9.]+)$',text,re.M)]
                        need(len(vals)==32 and all(math.isfinite(v) and v>0 for v in vals),'timing '+str(d)+' '+tag)
                        row[tag]=stats(vals);samples[arm][tag].extend(vals)
                print(arm,'PASS',row.get('GPU_US',{}).get('p50','quality'),flush=True)
        finally:
            complete=len(rows)==len(arms) and all(r['quality_pass'] and (phase=='quality' or 'GPU_US' in r and 'SERVICE_US' in r) for r in rows)
            report={'scope':p['scope'],'phase':phase,'complete':complete,'preflight_sha256':sha(PRE),'rows':rows}
            if complete and phase=='bench':
                need(all(len(v)==128 for a in samples.values() for v in a.values()),'aggregate size')
                report['aggregate']={a:{tag:stats(v) for tag,v in tags.items()} for a,tags in samples.items()}
            write(result/'summary.json',report)
    need(complete,'campaign failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');parser.add_argument('--local-authorized',choices=('quality','bench'));args=parser.parse_args()
    need(args.prepare != bool(args.local_authorized),'one phase');prepare() if args.prepare else run(args.local_authorized)
