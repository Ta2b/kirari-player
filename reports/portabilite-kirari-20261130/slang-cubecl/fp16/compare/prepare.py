"""Témoin CoopMat réel GLSL, Slang halo et fixtures exactes, CPU uniquement par défaut."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

job=Path(__file__).resolve().parent
fp16=job.parent;root=job.parents[4]
spirv=root/'build/chantier-nvidia/upgrade-11.5-20261130/build/src/gpu/vulkan/backend/kirari_vk_backend_spirv'
slangc=root/'build/rd-slang/usr/bin/slangc'
modes={'rife-c16-acc32':(16,False,True),'span-c48-acc32':(48,False,False),'span-c48-acc16':(48,True,False),
       'span-c64-acc32':(64,False,False),'span-c64-acc16':(64,True,False)}
shapes={'tiny':(17,13),'real':(960,540)}
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,obj):Path(p).write_text(json.dumps(obj,indent=2)+'\n')
def div(a,b):return (a+b-1)//b

def plan():
    arms={};logs=[]
    for kind,(c,acc,rife) in modes.items():
        kc_halo=32 if c==64 else 16
        spv=job/f'slang-halo-{kind}.spv'
        cmd=[str(slangc),str(job/'coopmat_halo.slang'),'-entry','main','-target','spirv','-profile','spirv_1_5','-O3',
             f'-DCHANNELS={c}',f'-DKC={kc_halo}',f'-DACC16={int(acc)}',f'-DRIFE_EPILOGUE={int(rife)}','-o',str(spv)]
        subprocess.run(cmd,check=True);subprocess.run(['spirv-val','--target-env','vulkan1.2',spv],check=True)
        logs.append(cmd)
        for shape,(w,h) in shapes.items():
            both={
                'slang-reference':{'shader':str(fp16/f'{kind}.spv'),'weights':'weights.f16','grid':[div(w*h,16),c//16]},
                'slang-halo':{'shader':str(spv),'weights':'packed.f16','grid':[div(w,16),div(h,8)]},
            }
            for variant in ('glsl-default','glsl-halo'):
                halo=variant=='glsl-halo'
                kc=kc_halo if halo else (64 if c==64 else 16)
                # net_lower_conv.cpp : TM=2, 4 sous-groupes, B lue directement, NTG=0, candidats réellement proposés.
                # RIFE ACT=Leaky sur la fixture dyadique : la somme+biais est EXACTEMENT FP16 ; fusion ou double arrondi équivalents ici.
                constants={0:1,1:1,2:1,3:1,4:1,5:1,6:c,7:c,8:c,9:1,10:c,11:h,12:w,13:c,14:h,15:w,
                           16:3,17:3,18:1,19:1,20:1,21:1,22:1,23:1,24:1,25:2 if rife else 1,26:'0.2' if rife else '0.0',
                           27:'0.0',28:'0.0',29:0,30:2,31:128,32:32,33:kc,34:0,35:0,36:0,37:0,38:int(halo),39:0}
                base=spirv/('net_conv_coopmat_acc16.spv' if acc else 'net_conv_coopmat_f16.spv')
                dst=job/f'{variant}-{kind}-{shape}.spv'
                cmd=['spirv-opt','--set-spec-const-default-value',' '.join(f'{k}:{v}' for k,v in constants.items()),
                     '--freeze-spec-const','--fold-spec-const-op-composite',str(base),'-o',str(dst)]
                subprocess.run(cmd,check=True);subprocess.run(['spirv-val','--target-env','vulkan1.2',dst],check=True);logs.append(cmd)
                both[variant]={'shader':str(dst),'source_shader':str(base),'source_sha256':sha(base),'constants':constants,
                               'weights':'packed.f16','grid':[div(w,16),div(h,8)] if halo else [div(w*h,128),1]}
            for arm in both.values():arm['shader_sha256']=sha(arm['shader'])
            arms[f'{kind}-{shape}']={'mode':kind,'width':w,'height':h,'channels':c,'arms':both}
    dump(job/'shader-plan.json',{'scope':'SPIR-V validés CPU, aucun périphérique','build_commands':logs,'arms':arms})
    print('PASS 10 contrats (5 modes × 2 tailles), 5 Slang nouveaux +20 GLSL figés')

def classes(tile,w,h,weights,bias):
    ph,pw,c=tile.shape
    # Classes du voisinage : résidu modulo la période, plus bords physiques distincts.
    yr=np.r_[0,np.arange(ph),(h-1)%ph];xr=np.r_[0,np.arange(pw),(w-1)%pw]
    yclass=np.arange(h)%ph+1;xclass=np.arange(w)%pw+1
    yclass[0]=0;yclass[-1]=ph+1;xclass[0]=0;xclass[-1]=pw+1
    sums=np.zeros((ph+2,pw+2,c),dtype=np.int64)
    for j in range(3):
        for i in range(3):
            v=tile[(yr[:,None]+j-1)%ph,(xr[None,:]+i-1)%pw].copy()
            if j==0:v[0]=0
            if j==2:v[-1]=0
            if i==0:v[:,0]=0
            if i==2:v[:,-1]=0
            sums+=v@weights[:,j,i,:].T
    z=sums+2*bias;assert np.max(np.abs(z))<=2*9*c+14<2048
    return z,yclass,xclass

def fixture(folder,c,shape):
    w,h=shapes[shape];folder.mkdir(exist_ok=False)
    if shape=='tiny':
        src=fp16/f'exact-c{c}';prior=json.loads((src/'manifest.json').read_text())
        for n,d in prior['sha256'].items():
            assert sha(src/n)==d;shutil.copy2(src/n,folder/n)
    else:
        rng=np.random.Generator(np.random.PCG64(0x9214F00D))
        tile=rng.integers(-2,3,(13,17,c),dtype=np.int64)
        weights=rng.integers(-1,2,(c,3,3,c),dtype=np.int64)
        bias=rng.integers(-7,8,(c,),dtype=np.int64)
        half=(tile/8).astype('<f2');half[np.arange(h)[:,None]%13,np.arange(w)[None,:]%17].tofile(folder/'x.f16')
        (weights/32).astype('<f2').tofile(folder/'weights.f16');(bias/128).astype('<f4').tofile(folder/'bias.f32')
        z,y,x=classes(tile,w,h,weights,bias)
        for kind,vals in [('span',np.maximum(z,0).astype('<f2')/np.float16(256)),
                          ('rife',np.where(z<0,z.astype(np.float32)*np.float32(.2)/256,z/256).astype('<f2'))]:
            np.ascontiguousarray(vals[y[:,None],x[None,:]],dtype='<f2').tofile(folder/f'{kind}.ref.f16')
    weights=np.fromfile(folder/'weights.f16',dtype='<f2').reshape(c,3,3,c)
    packed=np.ascontiguousarray(weights.transpose(1,2,3,0));assert np.array_equal(packed.transpose(3,0,1,2),weights)
    packed.tofile(folder/'packed.f16')
    dump(folder/'manifest.json',{'shape':[h,w,c],'weights':'OHWI / packed [KY][KX][CI][CO]','periodic':shape=='real',
                                 'gate':'exact FP16 codes; non-dyadic and saturation not exercised',
                                 'sha256':{p.name:sha(p) for p in folder.iterdir()}})

def self_test():
    rng=np.random.default_rng(19)
    for c in (16,48,64):
        tile=rng.integers(-2,3,(5,7,c));weights=rng.integers(-1,2,(c,3,3,c));bias=rng.integers(-7,8,c)
        h,w=13,17;z,y,x=classes(tile,w,h,weights,bias)
        full=tile[np.arange(h)[:,None]%5,np.arange(w)[None,:]%7]
        pad=np.pad(full,((1,1),(1,1),(0,0)));ref=np.zeros_like(full)
        for j in range(3):
            for i in range(3):ref+=pad[j:j+h,i:i+w]@weights[:,j,i,:].T
        assert np.array_equal(z[y[:,None],x[None,:]],ref+2*bias)
    print('PASS oracle périodique vs calcul entier direct, trois C et bords')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',action='store_true');p.add_argument('--self-test',action='store_true')
    p.add_argument('--shape',choices=shapes);p.add_argument('--channels',type=int,choices=(16,48,64));p.add_argument('--emit',type=Path)
    a=p.parse_args()
    if a.plan:plan()
    if a.self_test:self_test()
    if a.emit:
        assert a.shape and a.channels;fixture(a.emit,a.channels,a.shape)
