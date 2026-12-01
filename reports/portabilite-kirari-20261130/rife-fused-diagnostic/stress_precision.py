#!/usr/bin/env python3
"""CPU-only attribution of the already-captured red normalized-grid stress case."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx

import stage_oracle as s


HERE = Path(__file__).resolve().parent
CAP = HERE/'rife425-stress-stage-grid-next-v1.json'
DEFAULT_DUMP = Path('/dev/shm/kirari-rife-stage-grid-next-v1/stress')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dump',type=Path,default=DEFAULT_DUMP)
    p.add_argument('--early-only',action='store_true',help='separate receipt: targeted CPU mixed-boundary feasibility')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();assert not a.out.exists()
    cap=json.loads(CAP.read_text());reduction=tuple(cap['reductions']);half=s.rounder(True);fp32=s.rounder(False)
    for path,digest in cap['source_sha256'].items():assert s.sha(Path(path))==digest,path
    for name,digest in cap['gpu_stages']['sha256'].items():assert s.sha(a.dump/name)==digest,name
    def read(n,shape):return np.fromfile(a.dump/(n+'.f16'),'<f2').astype(np.float32).reshape(shape)
    data=read('input',(11,s.H,s.W));e_gpu=read('encode',(8,s.H,s.W));gpu=read('output',(3,s.H,s.W))
    xs=[read(f'X{k}',(15 if k==0 else 28,s.H//d,s.W//d)) for k,d in enumerate(reduction)]
    ys=[read(f'Y{k}',(52,s.H//d//2,s.W//d//2)) for k,d in enumerate(reduction)]
    model=onnx.load(s.DUMPS/'rife_v4.25-promoted.onnx')
    last=len(reduction)-1
    f=next(n for n in model.graph.node if n.op_type=='Add' and f'/block{last}/Split_output_0' in n.input)
    m=next(n for n in model.graph.node if n.op_type=='Sigmoid')
    for node,shape in ((f,(1,4,s.H,s.W)),(m,(1,1,s.H,s.W))):
        model.graph.output.append(onnx.helper.make_tensor_value_info(node.output[0],onnx.TensorProto.FLOAT,shape))
    whole=s.session(model,2);outs=dict(zip([x.name for x in whole.get_outputs()],whole.run(None,{whole.get_inputs()[0].name:data[None]})))
    ref,ref_flow,ref_mask=outs['output'][0],outs[f.output[0]][0],outs[m.output[0]][0]
    del model,whole,outs
    stem='rife_v4.25-fusion3-384x640-de0fb71ae50fe082';sessions=[]
    for i,shape in [(-1,(1,4,s.H,s.W))]+[(k,(1,52,s.H//d//2,s.W//d//2)) for k,d in enumerate(reduction)]:
        suffix='-encode.onnx' if i==-1 else f'-bloc{i}.onnx'
        model=s.promote(onnx.load(s.PARTS/(stem+suffix)));s.shape_output(model,shape);sessions.append(s.session(model,2))
    del model
    e_cpu=np.concatenate([s.run(sessions[0],data[3*j:3*j+3][None])[0] for j in range(2)])
    def piece(k,x,q):return q(s.run(sessions[k+1],x[None])[0])
    def metrics(x,y,q):
        im,flow,mask=s.finish(data,x,y,q,data)
        return {'image':s.metric(im,ref),'flow':s.metric(flow,ref_flow),'mask':s.metric(mask,ref_mask),'vs_gpu':s.metric(im,gpu),
                'flow_range':[float(flow.min()),float(flow.max())],'mask_range':[float(mask.min()),float(mask.max())]}
    def cascade(e,inside,interface,prefix=0):
        past=list(ys[:prefix]);x=xs[prefix-1] if prefix else None
        for k in range(prefix,len(reduction)):
            x=interface(s.glue(data,e,past,reduction,k,inside,data));past.append(piece(k,x,interface))
        return metrics(x,past[-1],inside)
    result={'scope':'one already-captured red scene; normalized grid, no GPU; same ONNX bytes, exact archived tensors; precision counterfactuals diagnostic',
            'capture_receipt_sha256':s.sha(CAP),'actual_vs_whole':s.metric(gpu,ref),'ablation':{},'prefix':{},'raw_stages':{}}
    for name,x in [('input',data),('encode',e_gpu),*[(f'X{k}',x) for k,x in enumerate(xs)],*[(f'Y{k}',y) for k,y in enumerate(ys)]]:
        result['raw_stages'][name]={'finite':bool(np.isfinite(x).all()),'absmax':float(np.abs(x).max()),'half_max_count':int(np.sum(np.abs(x)==65504.))}
    if a.early_only:
        def mixed(count):
            past=[]
            for k in range(len(reduction)):
                q=fp32 if k<count else half
                x=s.glue(data,e_cpu,past,reduction,k,q,data);past.append(piece(k,x,q))
            return metrics(x,past[-1],half)
        result['ablation']['CPU_half_encoder_only_FP32_suffix']=cascade(half(e_cpu),fp32,fp32)
        print('CPU_half_encoder_only_FP32_suffix',result['ablation']['CPU_half_encoder_only_FP32_suffix']['image']['db_unit'],flush=True)
        for k in (0,1,2,4):
            name=f'CPU_fp32_encode_first_{k}_blocks_fp32_remaining_half'
            result['ablation'][name]=mixed(k)
            print(name,result['ablation'][name]['image']['db_unit'],flush=True)
        a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');return
    for name,e,inside,interface in [('CPU_all_fp32',e_cpu,fp32,fp32),('CPU_half_interfaces_only',half(e_cpu),fp32,half),
                                   ('CPU_half_interfaces_and_glue',half(e_cpu),half,half),('GPU_encode_half_interfaces_and_glue',e_gpu,half,half),
                                   ('GPU_encode_FP32_suffix',e_gpu,fp32,fp32)]:
        result['ablation'][name]=cascade(e,inside,interface)
        print(name,result['ablation'][name]['image']['db_unit'],flush=True)
    # Keep genuine GPU prefix through each last completed block, then use exact promoted CPU pieces and FP32
    # normalized glue and finish. This is teacher intervention, not replay of hypothetical GPU precision.
    for n in range(1,len(reduction)+1):
        result['prefix'][str(n)] = cascade(e_gpu,fp32,fp32,prefix=n)
        print('GPU_prefix',n,result['prefix'][str(n)]['image']['db_unit'],flush=True)
    result['actual_teacher_half']=metrics(xs[-1],ys[-1],half)
    result['actual_teacher_fp32']=metrics(xs[-1],ys[-1],fp32)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
