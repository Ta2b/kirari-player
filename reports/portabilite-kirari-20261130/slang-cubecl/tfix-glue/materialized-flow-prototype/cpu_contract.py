"""CPU independent physical flow-write/warp-read contract, same original fixtures."""
import hashlib
import itertools
from pathlib import Path
import subprocess
import sys

import numpy as np

job=Path(__file__).resolve().parent
sys.path.insert(0,str(job.parent))
import blocks_fixture as b
from diagnose_blocks_hash import resize

F=np.float32
cases=[(w,h,half,native,stage) for (w,h),half,native,stage in itertools.product(((22,18),(34,26),(64,48)),(True,False),(False,True),(0,1,2))]


def shape_args(w,h,half,native,stage):return [str(w),str(h),'half' if half else 'full','native' if native else 'planar',str(stage)]
def sha_array(a):return hashlib.sha256(a.tobytes()).hexdigest()
def layout(args):
    old=subprocess.check_output([job.parent/'blocks_probe','--layout',*args],text=True)
    new=subprocess.check_output([job/'blocks_probe','--layout',*args],text=True)
    assert old==new,'forme historique changée'
    return np.asarray(list(map(int,new.split())),dtype=np.int64)


def tensor(zone,off,ld,w,h,native):
    a=zone[off:off+6*ld*w*h].view('<f2')
    return a.reshape(6,h,w,ld).transpose(0,3,1,2) if native else a.reshape(6,ld,h,w)


def partition(s,stage,exhaustive):
    off,ld,w,h=map(int,(s[4+stage],s[22+stage],s[10+stage],s[13+stage]));plane=w*h;native=bool(s[26]);end=off+6*ld*plane
    assert 0<=off<end<=s[29] and off%128==0
    if stage==0:return None,None
    assert ld in (26,32) and ld%2==0 and off%2==0
    # Prior graph output and X1 residual are in disjoint physical ranges.
    for a,n in [(int(s[7+stage-1]),6*int(s[25])*int(s[16+stage-1])*int(s[19+stage-1]))]+(
            [(int(s[5]),6*int(s[23])*int(s[11])*int(s[14]))] if stage==2 else []):
        assert a+n<=off or a>=end
    # Native c24/c25 adjacent, planar c24*plane always even, two complete planes.
    assert (24*plane)%2==0 and (26*plane)%2==0
    if not exhaustive:return None,None
    pair=np.arange(6*plane,dtype=np.int64);support=pair//plane;p=pair%plane
    flow=off+support*ld*plane+(p*ld+24 if native else 24*plane+2*p)
    assert np.all(flow%2==0) and all(flow>=off) and all(flow+1<end)
    assert len(np.unique(flow))==len(flow)
    all_pairs=off+np.arange(0,6*ld*plane,2,dtype=np.int64);local=all_pairs-off
    c0=local%ld if native else (local%(ld*plane))//plane
    c1=(local+1)%ld if native else ((local+1)%(ld*plane))//plane
    mask=(c0>=24)&(c0<26);other=(c1>=24)&(c1<26)
    assert np.array_equal(mask,other),'paire chevauche flot et autre canal'
    assert np.array_equal(np.sort(flow),all_pairs[mask]);glue=all_pairs[~mask]
    assert not np.intersect1d(flow,glue).size and len(flow)+len(glue)==len(all_pairs)
    return flow,glue


def warp(source,flow):
    # Lecture réelle des deux plans F16 matérialisés : quatre taps, zéros dehors, FP32 sans contraction.
    _,h,w=source.shape;Y,X=np.mgrid[:h,:w].astype(F)
    px=np.clip(X+flow[0].astype(F),F(-2),F(w+1));py=np.clip(Y+flow[1].astype(F),F(-2),F(h+1))
    ix=np.floor(px).astype(np.int64);iy=np.floor(py).astype(np.int64);wx=px-ix.astype(F);wy=py-iy.astype(F)
    z=np.zeros_like(source,dtype=F)
    for i in (0,1,2,3):
        x=ix+(i&1);y=iy+(i>>1);ok=(x>=0)&(x<w)&(y>=0)&(y<h)
        coeff=np.asarray((wx if i&1 else F(1)-wx)*(wy if i>>1 else F(1)-wy),dtype=F)
        v=source[:,np.clip(y,0,h-1),np.clip(x,0,w-1)].astype(F)
        z+=np.where(ok,v*coeff,F(0))
    return z.astype('<f2')


def simulate(case):
    w,h,half,native,l=case;args=shape_args(*case);s=layout(args);old,packs,zone,ref,_=b.fixture(*case)
    assert np.array_equal(s,old)
    flow,glue=partition(s,l,True)
    result=zone.copy();lw,lh,ld,off=map(int,(s[10+l],s[13+l],s[22+l],s[4+l]));plane=lw*lh
    packed=packs.ravel()
    def support(r):
        a=int(r*s[0]+s[l+1]);return packed[a:a+7*plane].view('<f2').reshape(7,lh,lw)
    out=np.zeros((6,ld,lh,lw),dtype='<f2');center=support(3)
    if l:
        pw,ph,yw,yh=map(int,(s[10+l-1],s[13+l-1],s[16+l-1],s[19+l-1]))
        previous=tensor(zone,int(s[7+l-1]),int(s[25]),yw,yh,native)[:,:11].astype(F)
        data=resize(previous,ph,pw,F(yw)/F(pw),F(yh)/F(ph))
        if l==2:data[:,:2]+=tensor(zone,int(s[5]),int(s[23]),pw,ph,native)[:,24:26].astype(F)
        data=resize(data,lh,lw,F(pw)/F(lw),F(ph)/F(lh))
        f=(F(2)*data[:,:2]).astype('<f2')
        codes=f.transpose(0,2,3,1).copy().view('<u2').ravel() if native else f.copy().view('<u2').ravel()
        result[flow]=codes[0::2];result[flow+1]=codes[1::2]
        # Dispatched warp must read the _materialised_ FP16 flow from physical output, not recompute it.
        material=tensor(result,off,ld,lw,lh,native)[:,24:26]
        assert np.array_equal(material.view('<u2'),f.view('<u2'))
        out[:,15:24]=data[:,2:].astype('<f2')
    for k,r in enumerate(b.frame_ids):
        moving=support(r)
        if l:moving=warp(moving,material[k])
        out[k,:3]=center[:3];out[k,3:6]=moving[:3];out[k,6:10]=center[3:];out[k,10:14]=moving[3:];out[k,14]=b.times[k]
    physical=(out.transpose(0,2,3,1).copy() if native else out).view('<u2').ravel()
    if l:
        # No writes by second dispatch to the two flow components; leave their bits intact.
        result[glue]=physical[glue-off];result[glue+1]=physical[glue+1-off]
    else:result[off:off+physical.size]=physical
    assert np.array_equal(result,ref),'independent CPU materialisation differs'
    return {'case':args,'sha256':{'shape.u32':sha_array(old),'packs.f16':sha_array(packs),'zone.f16':sha_array(zone),'zone.ref.f16':sha_array(ref)},
            'plane':plane,'odd_plane':bool(plane%2),'flow_pairs':len(flow) if l else 0,'glue_pairs':len(glue) if l else physical.size//2}


def validate_cpu():
    receipts=[simulate(case) for case in cases]
    for w,h,half,native,l in itertools.product((960,1920),(540,1080),(True,False),(False,True),(1,2)):
        partition(layout(shape_args(w,h,half,native,l)),l,False)
    return receipts
