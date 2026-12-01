#!/usr/bin/env python3
"""CPU arithmetic reuse proof, distinct half output rounding vs explicit RNE on deltas."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;OUT=HERE/'arithmetic-v1.json';rng=np.random.default_rng(20261130);N=4096


def round_half(x):return x.astype(np.float16).astype(np.float32)


def hcode(x,mode):
    half=x.astype(np.float16)
    if mode=='rtz':
        away=np.abs(half.astype(np.float32))>np.abs(x)
        half=np.where(away,np.nextafter(half,np.float16(0)),half).astype(np.float16)
    return half.view('<u2')


def down(c):
    w=np.array([.03125,.15625,.3125,.3125,.15625,.03125],np.float32);z=np.zeros(N,np.float32)
    for r in range(6):
        for q in range(6):z=z+(w[r]*w[q])*patch[:,c,r,q]
    return z


def flow(c):return round_half(np.float32(.5)*round_half(down(c)))


def warp(c,hx,hy):
    ux=np.clip(xs+hx,-2,481).astype(np.float32);uy=np.clip(ys+hy,-2,271).astype(np.float32)
    bx=np.floor(ux);by=np.floor(uy);wx=ux-bx;wy=uy-by;z=np.zeros(N,np.float32)
    for i in range(4):
        x=bx+(i&1);y=by+(i>>1);valid=(x>=0)&(x<480)&(y>=0)&(y<270)
        weight=np.where(valid,(wx if i&1 else np.float32(1)-wx)*(wy if i>>1 else np.float32(1)-wy),np.float32(0))
        z=z+weight*traits[:,c,i]
    return round_half(z)


patch=rng.normal(0,1.5,(N,6,6,6)).astype(np.float16).astype(np.float32);patch[:N//3,:,0,:]=0;patch[N//3:2*N//3,:,:,0]=0
# Include exact binary16 subnormal flow inputs around zero (still finite and exact).
patch[:16]=np.float32(2**-24);patch[16:32]=np.float32(-2**-24)
center=rng.uniform(-1,1,(N,7)).astype(np.float16).astype(np.float32);traits=rng.uniform(-1,1,(N,4,4)).astype(np.float16).astype(np.float32)
xs=rng.integers(0,480,N).astype(np.float32);ys=rng.integers(0,270,N).astype(np.float32);xs[:16]=0;ys[16:32]=269


def baseline(mode):
    a=np.empty((N,26),dtype='<u2')
    for c in range(26):
        if c<3:a[:,c]=center[:,c].astype(np.float16).view('<u2')
        elif c<6:a[:,c]=hcode(down(c),mode)
        elif c<9:a[:,c]=hcode(np.abs(round_half(down(c-3))-center[:,c-6]),mode)
        elif c<13:a[:,c]=center[:,c-6].astype(np.float16).view('<u2')
        elif c==24:a[:,c]=hcode(np.full(N,np.float32(-.66650390625)),mode)
        elif c==25:a[:,c]=hcode(down(2),mode)
        else:
            hx,hy=flow(0),flow(1)
            if c==21:a[:,c]=hcode(hx,mode)
            elif c==22:a[:,c]=hcode(hy,mode)
            elif c==23:a[:,c]=hcode(np.sqrt(hx*hx+hy*hy),mode)
            else:
                ch=c-13 if c<17 else c-17;wf=warp(ch,hx,hy)
                a[:,c]=hcode(wf if c<17 else np.abs(wf-center[:,3+ch]),mode)
    return a


def candidate(mode):
    a=np.empty((N,26),dtype='<u2')
    for c in range(3):
        d=down(c+3);a[:,c+3]=hcode(d,mode);a[:,c+6]=hcode(np.abs(round_half(d)-center[:,c]),mode)
    hx,hy=flow(0),flow(1);a[:,21]=hcode(hx,mode);a[:,22]=hcode(hy,mode);a[:,23]=hcode(np.sqrt(hx*hx+hy*hy),mode)
    for ch in range(4):
        wf=warp(ch,hx,hy);a[:,13+ch]=hcode(wf,mode);a[:,17+ch]=hcode(np.abs(wf-center[:,3+ch]),mode)
    a[:,25]=hcode(down(2),mode)
    for c in range(7):a[:,c if c<3 else c+6]=center[:,c].astype(np.float16).view('<u2')
    a[:,24]=hcode(np.full(N,np.float32(-.66650390625)),mode);return a


def main():
    assert not OUT.exists();results={}
    for mode in ('rne','rtz'):
        old,new=baseline(mode),candidate(mode);assert np.array_equal(old,new);results[mode]={'comparisons':int(old.size),'bit_exact':True}
    # A naive reuse of c3 stored by RTZ would alter the old explicit RNE difference; retain witness.
    d=down(3);packed=hcode(d,'rtz').view(np.float16).astype(np.float32);correct=hcode(np.abs(round_half(d)-center[:,0]),'rtz');naive=hcode(np.abs(packed-center[:,0]),'rtz')
    discrepancies=int(np.count_nonzero(correct!=naive));assert discrepancies>0
    all_half=np.arange(65536,dtype='<u2');finite=all_half[(all_half&0x7c00)!=0x7c00];assert np.array_equal(finite,finite.view(np.float16).astype(np.float32).astype(np.float16).view('<u2'))
    result={'scope':'CPU finite arithmetic/layout sample, exact same explicit RNE vs hcode semantics; actual GPU shader still requires bit-exact quality','pixels':N,'modes_simulated':results,'finite_half_roundtrip_codes':int(finite.size),'naive_rtz_reuse_disagreements':discrepancies,'source_level_down_calls_per_pixel':{'old_upper':29,'old_if_dead_branch_removed':27,'candidate':6},'warp_trait_calls_per_pixel':{'old':8,'candidate':4},'invocation_count_ratio':.5,'gpu_accessed':False}
    OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
