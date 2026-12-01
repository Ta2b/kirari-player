#!/usr/bin/env python3
"""CPU-only identity/rounding witness for vertical F(2,3) on real SPAN C64 weights.

It models FP32 matrix products and accumulation, not GPU MMA instruction ordering.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from prepare import SOURCE, SOURCE_SHA, here, need, sha

G=np.asarray([[1,0,0],[.5,.5,.5],[.5,-.5,.5],[0,0,1]],np.float32)
NODE='/block_3/c1_r/eval_conv/Conv'


def digest(a): return hashlib.sha256(a.tobytes()).hexdigest()


def measure(got,truth):
    d=got.astype(np.float64)-truth.astype(np.float64)
    rms=float(np.sqrt(np.mean(d*d))); peak=float(np.max(np.abs(truth)))
    return {'max_abs':float(np.max(np.abs(d))),'rms':rms,'p99_abs':float(np.quantile(np.abs(d),.99)),
            'db_peak':float(20*np.log10(peak/rms)) if rms else None,'finite':bool(np.isfinite(got).all())}


def direct(x,w,b):
    c,h,width=x.shape
    pad=np.pad(x,((0,0),(1,1),(1,1)))
    result=np.zeros((c,h,width),np.float32)
    for ky in range(3):
        for kx in range(3):
            t=pad[:,ky:ky+h,kx:kx+width]
            result+=(w[:,:,ky,kx]@t.reshape(c,-1)).reshape(result.shape)
    return np.maximum(result+b[:,None,None],0)


def vertical(x,w,b,half_transform):
    c,h,width=x.shape
    # Odd H: extra zero row only for the last dummy pair below the true output.
    pad=np.pad(x,((0,0),(1,1+h%2),(1,1)))
    pairs=(h+1)//2
    y=np.zeros((c,2*pairs,width),np.float32)
    q=lambda a:a.astype(np.float16).astype(np.float32) if half_transform else a
    # G computed in FP64 then rounded to FP16 if requested, as CUDA pack<C> algorithm.
    u=q(np.einsum('pr,oirx->poix',G.astype(np.float64),w.astype(np.float64)).astype(np.float32))
    for block in range(pairs):
        m=np.zeros((4,c,width),np.float32)
        for kx in range(3):
            d=[pad[:,2*block+i,kx:kx+width] for i in range(4)]
            v=q(np.stack((d[0]-d[2],d[1]+d[2],d[2]-d[1],d[1]-d[3])))
            for p in range(4): m[p]+=u[p,:,:,kx]@v[p]
        y[:,2*block]=m[0]+m[1]+m[2]
        y[:,2*block+1]=m[1]-m[2]-m[3]
    return np.maximum(y[:,:h]+b[:,None,None],0)


def main():
    need(sha(SOURCE)==SOURCE_SHA,'source différente')
    m=onnx.load(SOURCE);n=next(n for n in m.graph.node if n.name==NODE)
    init={i.name:numpy_helper.to_array(i) for i in m.graph.initializer}
    w=init[n.input[1]];b=init[n.input[2]]
    need(w.shape==(64,64,3,3) and b.shape==(64,) and w.dtype==np.float16,'poids C64')
    raw=(np.random.default_rng(20261130).uniform(-1,1,(64,11,17))).astype(np.float16)
    x=raw.astype(np.float32);wf=w.astype(np.float32);bf=b.astype(np.float32)
    ref=direct(x,wf,bf)
    no_round=vertical(x,wf,bf,False); rounded=vertical(x,wf,bf,True)
    out={'scope':'CPU isolated C64 actual weights, synthetic half input odd 11x17, ReLU; not whole image or GPU',
         'source_sha256':SOURCE_SHA,'node':NODE,'weight_sha256':digest(w),'bias_sha256':digest(b),
         'input_sha256':digest(raw),'shape':list(raw.shape),'direct_mac_per_horizontal_pair':18,
         'vertical_mac_per_horizontal_pair':12,'exact_math_f32':measure(no_round,ref),
         'fp16_transform_fp32_acc':measure(rounded,ref)}
    path=here/'vertical-math-cpu-v1.json';need(not path.exists(),'reçu existant')
    path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2))


if __name__=='__main__':main()
