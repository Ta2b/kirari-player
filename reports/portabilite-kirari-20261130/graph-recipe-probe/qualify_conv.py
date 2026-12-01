#!/usr/bin/env python3
"""CPU preflight and exclusive ABBA of one neutral fused C64 convolution recipe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
from recipe import qualify_capture, render_conv_config, require

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
WORK=ROOT/'build/chantier-nvidia/graph-recipe-probe'
IREE=HERE.parent/'iree-custom-c64'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--resume-v1',action='store_true');args=p.parse_args()
    receipt=json.loads((IREE/'cpu-v2/receipt.json').read_text());fixture={Path(k).name:Path(k) for k in receipt['fixtures']}
    for k,h in receipt['fixtures'].items():require(sha(Path(k))==h,'fixture changed: '+k)
    packed=IREE/'packed-c1.bin';require(packed.read_bytes()==fixture['w1.bin'].read_bytes()+fixture['b1.bin'].read_bytes(),'packed SPIR-V weights changed')
    recipe=json.loads((HERE/'conv-recipe.json').read_text());symbols=json.loads((HERE/'conv-symbols-sm89.json').read_text())
    require((WORK/'conv_generated.inc').read_text()==render_conv_config(recipe),'generated include differs')
    cuda=WORK/'cuda_conv_inventory';vk=WORK/'vulkan_conv_recipe'
    check=subprocess.run(['/opt/cuda/bin/cuobjdump','-symbols',str(cuda)],capture_output=True,text=True,check=True)
    require(symbols['conv3x3_bias_relu'] in check.stdout,'exact symbol missing')
    ptxas=(WORK/'ptxas-conv.log').read_text();require('for \'sm_89\'' in ptxas and '0 bytes spill stores, 0 bytes spill loads' in ptxas,'ptxas unavailable/spill')
    subprocess.run(['spirv-val','--target-env','vulkan1.2',str(fixture['relu.spv'])],check=True)
    pins={str(x):sha(x) for x in (cuda,vk,packed,WORK/'conv_generated.inc',WORK/'ptxas-conv.log',HERE/'conv-recipe.json',HERE/'conv-symbols-sm89.json')}
    if not args.local_authorized:print('PASS CPU preflight');return 0
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='0','GPU0 required')
    out=WORK/('conv-abba-v2' if args.resume_v1 else 'conv-abba-v1');out.mkdir()
    data={'scope':'real historical C64 960x540, one fused conv+bias+ReLU per CUDA Graph / Vulkan command, exact FP16 historical oracle, not full product precision',
          'pins':pins,'fixtures':receipt['fixtures'],'rows':[],'complete':False}
    cmd={'cuda':[str(cuda),'--authorized-owner',str(fixture['activations.f16']),str(fixture['poids.bin']),str(fixture['cuda-direct-960x540.f16'])],
         'vulkan':[str(vk),'--authorized-owner',str(fixture['relu.spv']),str(fixture['activations.f16']),str(packed),str(fixture['cuda-direct-960x540.f16'])]}
    def summarize(row,stdout):
        k=row['arm']
        payload=json.loads(stdout if k=='cuda' else stdout.strip().splitlines()[-1]);require(payload['oracle_exact'] and payload['elements']==33177600,'exact output missing')
        if k=='cuda':row['coverage']=qualify_capture(recipe,payload,symbols)
        else:require(payload['dispatch']==recipe['operations'][0]['vulkan']['grid'],'Vulkan geometry differs')
        for key in ('service_us','gpu_us'):
            values=payload[key];require(len(values)==32 and all(0<x<100000 for x in values),'sample count/values')
            ordered=sorted(values);row[key]={'p50':statistics.median(values),'p95':ordered[30],'p99':ordered[-1]}
    try:
        schedule=list(enumerate(('cuda','vulkan','vulkan','cuda')))
        if args.resume_v1:
            prior=json.loads((WORK/'conv-abba-v1/summary.json').read_text());require(prior['pins']==pins and prior['fixtures']==receipt['fixtures'] and not prior['complete'] and len(prior['rows'])==1 and prior['rows'][0]['exit']==0,'prior arm not reusable')
            row=prior['rows'][0];src=WORK/'conv-abba-v1/0-cuda.stdout';summarize(row,src.read_text());row['reused_raw_sha256']=sha(src)
            data['rows'].append(row);data['interrupted_schedule']='A1 valid, parser attempted last line of multiline JSON; no reroll; device_after unavailable';schedule=schedule[1:]
        for i,k in schedule:
            state=subprocess.check_output(['nvidia-smi','--query-gpu=name,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu','--format=csv,noheader'],text=True)
            proc=subprocess.run(cmd[k],capture_output=True,text=True,timeout=45)
            (out/f'{i}-{k}.stdout').write_text(proc.stdout);(out/f'{i}-{k}.stderr').write_text(proc.stderr)
            row={'arm':k,'exit':proc.returncode,'device_before':state}
            data['rows'].append(row);require(proc.returncode==0,'arm failed: '+k)
            summarize(row,proc.stdout)
            row['device_after']=subprocess.check_output(['nvidia-smi','--query-gpu=name,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu','--format=csv,noheader'],text=True)
        require(all(sha(Path(k))==v for k,v in pins.items()),'artifact changed during run')
        data['complete']=True;return 0
    finally:
        (out/'summary.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':raise SystemExit(main())
