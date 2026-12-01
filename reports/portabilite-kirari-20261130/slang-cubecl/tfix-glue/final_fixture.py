"""Oracle CPU de confiance et mélange TFix. Matérialise les champs, indépendant du shader à la demande."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from fixture import job, poison, resize, blur_integer
from blocks_fixture import contract, stored, frame_ids, times

F=np.float32

def layout(w,h,half,native,stage):
    s=np.array([int(q) for q in subprocess.check_output([job/'final_probe','--layout',str(w),str(h),'half' if half else 'full','native' if native else 'planar',stage],text=True).split()],dtype='<u4')
    b,dims,outs,xlds,yld=contract(w,h,half,native,2);assert np.array_equal(s[:30],b)
    align=lambda q:(q+127)//128*128
    plane=dims[2][0]*dims[2][1];ci=int(b[9])+align(6*yld*outs[2][0]*outs[2][1]);ml=ci+align(6*(32 if native else 25)*plane)
    co=ml+align(6*plane);no=co+align(6*(8 if native else 1)*plane) if half else 0
    stride=(12 if half else 3)*w*h
    expected=[w,h,ci,ml,co,no,int(b[29]),int(b[29])+stride,stride,32 if native else 25,8 if native else 1]
    assert list(s[30:])==expected
    return s,dims,outs,xlds,yld


def raw_images(w,h,half,kind):
    x,y=np.meshgrid(np.arange(w*(2 if half else 1)),np.arange(h*(2 if half else 1)))
    c=np.arange(3)[:,None,None];arr=[]
    for k in range(7):
        phase=0 if kind=='held' else (k-3)*5
        img=((3*x+7*y+11*c+phase)%51+5)/64
        if kind=='cut' and k!=3:img=1-img
        arr.append(img.astype('<f2'))
    return np.stack(arr)


def prepare_packs(w,h,half,kind,s,dims,rgb):
    imgs=rgb.astype(F)
    if half:imgs=imgs.reshape(7,3,h,2,w,2).sum((3,5))*F(.25)
    imgs=imgs.astype('<f2');packed=np.full((7,int(s[0])),poison,dtype='<u2');levels=[]
    y,x=np.indices((h,w));c=np.arange(4)[:,None,None]
    for r in range(7):
        traits=(((3*x+5*y+7*c+(0 if kind=='held' else 11*r))%31)-15)/32
        if half:packed[r,:3*w*h]=imgs[r].view('<u2').ravel()
        off=(3*w*h+127)//128*128 if half else 0
        packed[r,off:off+4*w*h]=traits.astype('<f2').view('<u2').ravel()
        z=np.concatenate([imgs[r].astype(F),traits.astype(F)])
        numer=(z*F(256)).astype(np.int64);assert np.array_equal(numer/256,z)
        mat=blur_integer(numer).astype(F)/F(65536)
        pyr=[]
        for l,(lw,lh) in enumerate(dims):
            v=resize(mat,lh,lw,F).astype('<f2');at=int(s[1+l]);packed[r,at:at+v.size]=v.view('<u2').ravel();pyr.append(v)
        levels.append(pyr)
    return imgs,packed,levels


def last_inputs(dims,outs,kind):
    lw,lh=dims[2];yw,yh=outs[2]
    x2=np.zeros((6,26,lh,lw),dtype='<f2');y2=np.zeros((6,11,yh,yw),dtype='<f2')
    if kind=='cut':x2[:,24]=128;y2[:,2]=-4
    if kind=='motion':
        k,y,x=np.indices((6,lh,lw));x2[:,24]=((k+2*x+y)%9-4)/8;x2[:,25]=((2*k+x+3*y)%9-4)/8
        k,y,x=np.indices((6,yh,yw));y2[:,0]=((2*k+x+y)%7-3)/4;y2[:,1]=((k+2*x+y)%7-3)/4;y2[:,2]=((k+x+2*y)%13-6)/8
        x2[0,24]-=5;x2[1,25]+=4
    return x2,y2


def warp_f32(src,flow):
    _,h,w=src.shape;yy,xx=np.indices((h,w),dtype=F)
    tx=np.clip(xx+flow[0].astype(F),-2,w+1);ty=np.clip(yy+flow[1].astype(F),-2,h+1)
    x0=np.floor(tx).astype(np.int64);y0=np.floor(ty).astype(np.int64);wx=tx-x0.astype(F);wy=ty-y0.astype(F)
    v=np.zeros_like(src,dtype=F);valid=np.zeros((h,w),dtype=F)
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        x=x0+dx;y=y0+dy;good=(x>=0)&(x<w)&(y>=0)&(y<h)
        weight=np.where(good,(wx if dx else F(1)-wx)*(wy if dy else F(1)-wy),F(0))
        v+=src[:,np.clip(y,0,h-1),np.clip(x,0,w-1)].astype(F)*weight;valid+=weight
    return v,valid


def filtered_half(cells):
    # Convolution 6×6 suivie de décimation, extension nulle à full.
    c,h,w=cells.shape;pad=np.pad(cells.astype(F),((0,0),(2,2),(2,2)))
    weight=np.array([1,5,10,10,5,1],dtype=F)/F(32);out=np.zeros((c,h//2,w//2),dtype=F)
    for y in range(6):
        for x in range(6):out+=weight[y]*weight[x]*pad[:,y:y+h:2,x:x+w:2]
    return out


def fields(w,h,imgs,levels,x2,y2):
    lw,lh=w//2,h//2
    conf=np.zeros((6,25,lh,lw),dtype='<f2');mask=np.zeros((6,1,lh,lw),dtype='<f2')
    flows=[];warps=[];valids=[];low=[]
    for k,r in enumerate(frame_ids):
        v=resize(y2[k,:3].astype(F),lh,lw,F);v[:2]+=x2[k,24:26].astype(F);low.append(v)
        full=resize(v,h,w,F);f=(F(2)*full[:2]).astype('<f2');war,valid=warp_f32(imgs[r],f)
        cell=np.concatenate([f,full[2:3].astype('<f2'),war.astype('<f2')]);down=filtered_half(cell)
        half_flow=(F(.5)*down[:2].astype('<f2').astype(F)).astype('<f2');mi=down[2:3].astype('<f2');wi=down[3:6].astype('<f2')
        ci=levels[3][2][:3];ct=levels[3][2][3:];wt,_=warp_f32(levels[r][2][3:],half_flow);wt=wt.astype('<f2')
        norm=np.sqrt(np.sum(half_flow.astype(F)**2,axis=0,keepdims=True)).astype('<f2')
        x=np.concatenate([ci,wi,np.abs(wi.astype(F)-ci.astype(F)).astype('<f2'),ct,wt,np.abs(wt.astype(F)-ct.astype(F)).astype('<f2'),
                          half_flow,norm,np.full((1,lh,lw),times[k],dtype='<f2')])
        assert x.shape[0]==25;conf[k]=x;mask[k]=mi;flows.append(f);warps.append(war);valids.append(valid)
    return conf,mask,np.stack(warps),np.stack(valids)


def blend(img,warps,valid,mask,head):
    h,w=img.shape[1:];num=np.zeros_like(img,dtype=F);sa=np.zeros((h,w),dtype=F);ss=sa.copy()
    sigmoid=lambda x:F(1)/(F(1)+np.exp(-x,dtype=F))
    for k in range(6):
        conf=resize(head[k].astype(F)+mask[k].astype(F),h,w,F)[0];weight=sigmoid(conf)*valid[k]
        sk=sigmoid((weight-F(.60009765625))*F(12));a=weight*sk
        num+=a*warps[k];sa+=a;ss+=sk
    den=np.maximum(sa+F(1),F(1.0132789611816406e-06));g=sigmoid((ss-F(.5))*F(4))
    c=img.astype(F);return (c+g*((c+num)/den-c)).astype('<f2')


def fixture(w,h,half,native,stage,kind):
    s,dims,outs,xlds,yld=layout(w,h,half,native,stage);rgb=raw_images(w,h,half,kind);images,packs,levels=prepare_packs(w,h,half,kind,s,dims,rgb)
    x2,y2=last_inputs(dims,outs,kind);conf,mask,warps,valid=fields(w,h,images,levels,x2,y2)
    zone=np.full(int(s[29]),poison,dtype='<u2')
    def insert(v,slot,ld):
        p=stored(v,ld,native);off=int(s[slot]);zone[off:off+len(p)]=p
    insert(x2,6,xlds[2]);insert(y2,9,yld)
    def fill(v,slot):
        o=int(s[slot]);zone[o:o+v.size]=v.view('<u2').ravel()
    k,y,x=np.indices((6,h//2,w//2));head=((k+2*y+x)%9-4).astype(F)/F(2)
    if kind=='held':head[:]=2
    if kind=='cut':head[:]=-4
    head=head[:,None].astype('<f2')
    if stage=='blend':insert(conf,32,int(s[39]));fill(mask,33);insert(head,34,int(s[40]))
    ref=np.full(int(s[37]),poison,dtype='<u2');ref[:len(zone)]=zone
    def put(v,slot):
        o=int(s[slot]);ref[o:o+v.size]=v.view('<u2').ravel()
    if stage=='conf':
        p=stored(conf,int(s[39]),native);o=int(s[32]);ref[o:o+len(p)]=p;put(mask,33)
    else:
        net=blend(images[3],warps,valid,mask,head)
        if half:
            put(net,35);delta=net.astype(F)-images[3].astype(F);result=(rgb[3].astype(F)+resize(delta,2*h,2*w,F)).astype('<f2')
        else:result=net
        put(result,36)
        if kind in ('held','cut'):
            assert np.array_equal(net.view('<u2'),images[3].view('<u2')) and np.array_equal(result.view('<u2'),rgb[3].view('<u2'))
        else:assert np.any(result!=rgb[3])
    outside=int(np.sum(valid==0));partial=int(np.sum((valid>0)&(valid<1)))
    if kind=='held':assert np.all(valid==1)
    if kind=='cut':assert np.all(valid==0)
    if kind=='motion':assert outside>0 and partial>0
    return s,packs,rgb,zone,ref,(outside,partial)


def save(folder,w,h,half,native,stage,kind):
    s,p,r,z,ref,n=fixture(w,h,half,native,stage,kind);folder.mkdir()
    for name,value in [('shape.u32',s),('packs.f16',p),('rgb.f16',r),('zone.f16',z),('final.ref.f16',ref)]:value.tofile(folder/name)
    result={'w':w,'h':h,'half':half,'native':native,'stage':stage,'kind':kind,'zone_and_output_codes':int(ref.size),
            'invalid_support_positions':n[0],'partial_support_positions':n[1],
            'gate':'exact except motion RGB blend output <=1 FP16 ULP',
            'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.iterdir()}}
    (folder/'manifest.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--self-test',action='store_true');a.add_argument('--out',type=Path)
    a.add_argument('--w',type=int,default=22);a.add_argument('--h',type=int,default=18);a.add_argument('--full',action='store_true')
    a.add_argument('--native',action='store_true');a.add_argument('--stage',choices=('conf','blend'),default='blend');a.add_argument('--kind',choices=('held','cut','motion'),default='motion');p=a.parse_args()
    if p.self_test:
        for w,h in ((22,18),(34,26)):
            for half in (True,False):
                for native in (False,True):
                    for stage in ('conf','blend'):
                        for kind in ('held','cut','motion'):
                            s,_,_,_,r,n=fixture(w,h,half,native,stage,kind);print('CPU',w,h,half,native,stage,kind,r.size,n,flush=True)
        for half in (True,False):
            for native in (False,True):
                layout(960,540,half,native,'conf');layout(960,540,half,native,'blend')
        print('CPU PASS : 48 fixtures + 8 layouts réel ; aucun GPU')
    else:
        if not p.out:a.error('--out requis')
        save(p.out,p.w,p.h,not p.full,p.native,p.stage,p.kind)
