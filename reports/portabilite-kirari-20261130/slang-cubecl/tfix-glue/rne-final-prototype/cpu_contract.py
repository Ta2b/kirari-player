"""Test CPU exact du helper GLSL et des 48 fixtures finales avec chaque frontière RNE."""
import hashlib
import itertools
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np

job=Path(__file__).resolve().parent
sys.path.insert(0,str(job.parent))
import final_fixture as f
from fixture import poison,resize
from blocks_fixture import stored

F=np.float32
cases=[(w,h,half,native,stage,kind) for (w,h),half,native,stage,kind in itertools.product(((22,18),(34,26)),(True,False),(False,True),('conf','blend'),('held','cut','motion'))]


def quantize(values):
    values=np.ascontiguousarray(values,dtype='<f4')
    out=subprocess.run([job/'rne_host'],input=values.tobytes(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=20).stdout
    assert len(out)==values.nbytes,'sortie hôte tronquée'
    return np.frombuffer(out,dtype='<f4').reshape(values.shape)


def check_bits(values):
    values=np.ascontiguousarray(values,dtype='<f4');received=quantize(values);raw=received.view('<u4')
    with warnings.catch_warnings(),np.errstate(over='ignore',invalid='ignore',under='ignore'):
        warnings.simplefilter('ignore');expected=values.astype('<f2').astype('<f4')
    nan=np.isnan(values);normal=~nan;assert np.array_equal(raw[normal],expected.view('<u4')[normal]),'valeur finie/inf/signée différente'
    assert np.array_equal(raw[nan],(values.view('<u4')[nan]&0x80000000)|0x7fc00000),'NaN quiet/ signe différent'
    return int(values.size),int(nan.sum()),int((raw&0x7fffffff==0).sum())


def arithmetic():
    with warnings.catch_warnings(),np.errstate(invalid='ignore'):
        warnings.simplefilter('ignore');half_codes=np.arange(65536,dtype='<u2').view('<f2').astype('<f4')
    positive=np.arange(0x7c00,dtype='<u2').view('<f2').astype(F)
    mid=(positive[:-1].astype(np.float64)+positive[1:].astype(np.float64)).astype(F)*F(.5)
    mid=np.concatenate([mid,np.array([65520],dtype=F)]) # midpoint max normal / overflow
    neighbours=np.concatenate([np.nextafter(mid,-np.inf,dtype=F),mid,np.nextafter(mid,np.inf,dtype=F)])
    neighbours=np.concatenate([neighbours,-neighbours])
    rng=np.random.default_rng(20261130);raw=rng.integers(0,1<<32,200000,dtype=np.uint32).view('<f4')
    boundaries=np.array([0,-0.0,2.0**-25,-2.0**-25,2.0**-24,-2.0**-24,2.0**-14,-2.0**-14,
                         65504,-65504,65520,-65520,np.inf,-np.inf,np.nan,-np.nan],dtype=F)
    groups={'all_binary16_codes':half_codes,'all_finite_midpoints_and_neighbours_signed':neighbours,'random_raw_binary32':raw,'boundaries':boundaries}
    return {name:{'inputs':n,'nan':nan,'quantized_zero':zero} for name,v in groups.items() for n,nan,zero in [check_bits(v)]}


def fields(w,h,images,levels,x2,y2):
    lw,lh=w//2,h//2;conf=np.zeros((6,25,lh,lw),dtype='<f2');mask=np.zeros((6,1,lh,lw),dtype='<f2');warps=[];valids=[]
    for k,r in enumerate(f.frame_ids):
        low=resize(y2[k,:3].astype(F),lh,lw,F);low[:2]+=x2[k,24:26].astype(F);full=resize(low,h,w,F)
        flow=quantize(F(2)*full[:2]);war,valid=f.warp_f32(images[r],flow)
        cell=np.concatenate([flow.astype('<f2'),full[2:3].astype('<f2'),war.astype('<f2')]);down=f.filtered_half(cell)
        half_flow=quantize(F(.5)*quantize(down[:2]));mi=down[2:3].astype('<f2');wi=quantize(down[3:6])
        ci=levels[3][2][:3];ct=levels[3][2][3:];traits,_=f.warp_f32(levels[r][2][3:],half_flow);wt=quantize(traits)
        norm=np.sqrt(np.sum(half_flow**2,axis=0,keepdims=True)).astype('<f2')
        conf[k]=np.concatenate([ci,wi,np.abs(wi-ci.astype(F)),ct,wt,np.abs(wt-ct.astype(F)),half_flow,norm,
                                np.full((1,lh,lw),f.times[k],dtype='<f2')]).astype('<f2')
        mask[k]=mi;warps.append(war);valids.append(valid)
    return conf,mask,np.stack(warps),np.stack(valids)


def sha_array(v):return hashlib.sha256(v.tobytes()).hexdigest()
def case_args(w,h,half,native,stage,kind):return [str(w),str(h),'half' if half else 'full','native' if native else 'planar',stage,kind]


def validate_cases():
    receipts=[];cached={}
    for case in cases:
        w,h,half,native,stage,kind=case;args=case_args(*case);s,dims,outs,_,_=f.layout(w,h,half,native,stage)
        new=subprocess.check_output([job/'final_probe','--layout',*args[:-1]],text=True).split()
        assert list(map(int,new))==[int(v) for v in s]
        s0,p,r,z,ref,_=f.fixture(*case);assert np.array_equal(s,s0)
        key=w,h,half,native,kind
        if key not in cached:
            images,_,levels=f.prepare_packs(w,h,half,kind,s,dims,r);x2,y2=f.last_inputs(dims,outs,kind)
            candidate=fields(w,h,images,levels,x2,y2);oracle=f.fields(w,h,images,levels,x2,y2)
            assert all(np.array_equal(a.view('<u2' if a.dtype==np.float16 else '<u4'),b.view('<u2' if b.dtype==np.float16 else '<u4')) for a,b in zip(candidate,oracle)), 'boundary candidate differs from oracle'
            cached[key]=candidate,images
        (conf,mask,warps,valid),images=cached[key]
        result=np.full(int(s[37]),poison,dtype='<u2');result[:len(z)]=z
        def put(v,slot):o=int(s[slot]);result[o:o+v.size]=v.view('<u2').ravel()
        if stage=='conf':
            codes=stored(conf,int(s[39]),native);o=int(s[32]);result[o:o+len(codes)]=codes;put(mask,33)
        else:
            head=np.empty((6,1,h//2,w//2),dtype='<f2');k,y,x=np.indices((6,h//2,w//2));head[:,0]=((k+2*y+x)%9-4).astype(F)/F(2)
            if kind=='held':head[:]=2
            if kind=='cut':head[:]=-4
            net=f.blend(images[3],warps,valid,mask,head)
            if half:
                put(net,35);delta=net.astype(F)-images[3].astype(F);rgb=(r[3].astype(F)+resize(delta,2*h,2*w,F)).astype('<f2')
            else:rgb=net
            put(rgb,36)
        assert np.array_equal(result,ref),'whole final physical zone differs'
        receipts.append({'case':args,'sha256':{n:sha_array(v) for n,v in [('shape.u32',s),('packs.f16',p),('rgb.f16',r),('zone.f16',z),('final.ref.f16',ref)]}})
    return receipts
