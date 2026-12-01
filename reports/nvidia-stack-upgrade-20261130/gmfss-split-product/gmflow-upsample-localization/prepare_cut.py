#!/usr/bin/env python3
"""Static CPU-only cut of the full-control learned GMFlow upsampler, not a new precision variant."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
MODEL=ROOT/'build/chantier-nvidia/lot3-gmflow-full-control-20261129/variant/model.onnx'
SHA='f7ee7aa3910a94f841935f73959f5c436bc70ad5ff3e778d2f04bf91981dbcf2'
FLOW='__m3_precision__2062'   # /flownet/feature_flow_attn_1/Transpose_6
LOGITS='__m3_precision__2074' # /flownet/upsampler/upsampler.2/Conv
OUTS=('__m3_precision__2093','__m3_precision__2097') # internal F32 Div_1/2, before FP16 storage
FLOW_SHAPE=(2,2,72,120); LOGIT_SHAPE=(2,144,72,120); OUT_SHAPE=(1,2,576,960)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cut():
    assert sha(MODEL)==SHA
    m=onnx.load(MODEL)
    producers={o:i for i,n in enumerate(m.graph.node) for o in n.output}
    initials={i.name:i for i in m.graph.initializer}
    keep=set(); used_initials=set(); todo=list(OUTS)
    while todo:
        value=todo.pop()
        if value in (FLOW,LOGITS,''): continue
        if value in initials:used_initials.add(value);continue
        idx=producers[value]
        if idx in keep:continue
        keep.add(idx);todo.extend(m.graph.node[idx].input)
    assert len(keep)==128 and not any(m.graph.node[i].op_type in ('Conv','MatMul','Gemm','GridSample') for i in keep)
    info=lambda name,shape:helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,shape)
    g=helper.make_graph([m.graph.node[i] for i in sorted(keep)],'gmflow-final-upsample-control-cut',
                        [info(FLOW,FLOW_SHAPE),info(LOGITS,LOGIT_SHAPE)],
                        [info(name,OUT_SHAPE) for name in OUTS],
                        initializer=[initials[name] for name in sorted(used_initials)])
    out=onnx.ModelProto();out.CopyFrom(m);out.graph.CopyFrom(g)
    onnx.checker.check_model(out)
    return out


def halfpixel2(a):
    _,_,h,w=a.shape
    yy=np.clip((np.arange(2*h,dtype=np.float32)+.5)*.5-.5,0,h-1)
    xx=np.clip((np.arange(2*w,dtype=np.float32)+.5)*.5-.5,0,w-1)
    y0=yy.astype(np.int32);x0=xx.astype(np.int32)
    y1=np.minimum(y0+1,h-1);x1=np.minimum(x0+1,w-1)
    wy=yy-y0.astype(np.float32);wx=xx-x0.astype(np.float32)
    top=a[:,:,y0[:,None],x0[None,:]]*(1-wx)+a[:,:,y0[:,None],x1[None,:]]*wx
    bottom=a[:,:,y1[:,None],x0[None,:]]*(1-wx)+a[:,:,y1[:,None],x1[None,:]]*wx
    return top*(1-wy[:,None])+bottom*wy[:,None]


def uniform_oracle(flow):
    # Softmax(zeros)=1/9. Convex 9-neighbour upsample x4, then external half-pixel resize x2 + /0.5.
    pad=np.pad(flow*4,((0,0),(0,0),(1,1),(1,1)))
    total=np.zeros_like(flow)
    for dy in range(3):
        for dx in range(3):total+=pad[:,:,dy:dy+72,dx:dx+120]/np.float32(9)
    up=np.repeat(np.repeat(total,4,axis=2),4,axis=3)
    return halfpixel2(up)*2


def main():
    m=cut();opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s=ort.InferenceSession(m.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    rng=np.random.default_rng(20261130)
    flow=rng.uniform(-3,3,FLOW_SHAPE).astype(np.float32);logits=np.zeros(LOGIT_SHAPE,np.float32)
    out=np.concatenate(s.run(None,{FLOW:flow,LOGITS:logits}),axis=0);want=uniform_oracle(flow)
    d=out.astype(np.float64)-want.astype(np.float64)
    assert out.shape==(2,2,576,960) and np.isfinite(out).all() and np.max(np.abs(d))<1e-5
    path=HERE/'upsample-cut-fp32.onnx';report=HERE/'cut-receipt.json'
    assert not path.exists() and not report.exists()
    onnx.save(m,path)
    proof={'scope':'CPU structural cut and synthetic uniform-softmax math; no GPU, no whole-model rerun',
           'source_sha256':SHA,'cut_sha256':sha(path),'nodes':len(m.graph.node),'ort':ort.__version__,
           'inputs':{FLOW:FLOW_SHAPE,LOGITS:LOGIT_SHAPE},'outputs':{name:OUT_SHAPE for name in OUTS},
           'bytes_capture_flow_and_logits':(np.prod(FLOW_SHAPE)+np.prod(LOGIT_SHAPE)).item()*4,
           'synthetic_teacher_control':{'max_abs':float(np.max(np.abs(d))),
                                        'rmse':float(np.sqrt(np.mean(d*d))),'shape':list(out.shape)},
           'future_method':'same graph cut with four combinations oracle/candidate pre_flow × oracle/candidate logits; original oracle and masks unchanged'}
    report.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
