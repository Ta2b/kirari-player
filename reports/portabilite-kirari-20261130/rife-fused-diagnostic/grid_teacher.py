#!/usr/bin/env python3
"""CPU coordinate ablation on the captured GPU piece tensors; no GPU or product changes."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import stage_oracle as s

HERE=Path(__file__).resolve().parent
CAP=HERE/'rife425-calibration-stage-gpu.json'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dump',type=Path,default=Path('/dev/shm/kirari-rife-stage'))
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists()
    old=json.loads(CAP.read_text());reduction=tuple(old['reductions']);q=s.rounder(True)
    for path,sha in old['source_sha256'].items():assert s.sha(Path(path))==sha,path
    for name,sha in old['gpu_stages']['sha256'].items():assert s.sha(a.dump/name)==sha,name
    def read(n,shape):return np.fromfile(a.dump/(n+'.f16'),'<f2').astype(np.float32).reshape(shape)
    data=read('input',(11,s.H,s.W));e=read('encode',(8,s.H,s.W));gpu=read('output',(3,s.H,s.W))
    xs=[read(f'X{k}',(15 if k==0 else 28,s.H//d,s.W//d)) for k,d in enumerate(reduction)]
    ys=[read(f'Y{k}',(52,s.H//d//2,s.W//d//2)) for k,d in enumerate(reduction)]
    model=onnx.load(s.DUMPS/'rife_v4.25-promoted.onnx');whole=s.session(model,2)
    ref=s.run(whole,data[None])[0]
    del model,whole
    stem='rife_v4.25-fusion3-384x640-de0fb71ae50fe082';sessions=[]
    for k,d in enumerate(reduction):
        m=s.promote(onnx.load(s.PARTS/(stem+f'-bloc{k}.onnx')));s.shape_output(m,(1,52,s.H//d//2,s.W//d//2))
        sessions.append(s.session(m,2))
    del m
    def piece(k,x):return q(s.run(sessions[k],x[None])[0])
    def compare(x,y,grid):return s.metric(s.finish(data,x,y,q,grid)[0],ref)
    residual=[y-piece(k,x) for k,(x,y) in enumerate(zip(xs,ys,strict=True))]
    result={'scope':'normalized V1 grid from exact FP16 input promoted to float for coordinates; measured GPU encoder and piece residual injection diagnostics, not GPU output under new input',
            'source_receipt_sha256':s.sha(CAP),'gpu_vs_whole':s.metric(gpu,ref),
            'finish_only_pixel_teacher':compare(xs[-1],ys[-1],None),
            'finish_only_normalized_actual_gpu_X4Y4':compare(xs[-1],ys[-1],data),'teacher_last_block':{},'cascades':{}}
    # Only X4 is changed, keeping all earlier actual GPU pieces identical and using a fresh CPU B4.
    for grid_name,grid in [('pixel',None),('normalized',data)]:
        x=s.glue(data,e,ys[:4],reduction,4,q,grid);y=piece(4,x)
        result['teacher_last_block'][grid_name]={'x_vs_actual':s.metric(x,xs[-1]),'y_vs_actual':s.metric(y,ys[-1]),
            'image_vs_whole':compare(x,y,grid),'residual_injected_vs_whole':compare(x,q(y+residual[4]),grid)}
    # Full cascade with the measured GPU encoder, replacing only the glue grid. Counterfactual CNN outputs
    # are computed on CPU, with/without the measured old-X errors; the errors may not transfer to new X.
    for grid_name,grid in [('pixel',None),('normalized',data)]:
        for add_residual in (False,True):
            past=[]
            for k in range(len(reduction)):
                x=s.glue(data,e,past,reduction,k,q,grid);y=piece(k,x)
                if add_residual:y=q(y+residual[k])
                past.append(y)
            image,flow,mask=s.finish(data,x,y,q,grid)
            result['cascades'][f'{grid_name}-'+('measured-residual-proxy' if add_residual else 'cpu-pieces')]={
                'vs_whole':s.metric(image,ref),'vs_actual_gpu':s.metric(image,gpu),
                'flow_range':[float(flow.min()),float(flow.max())],'mask_range':[float(mask.min()),float(mask.max())]}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
