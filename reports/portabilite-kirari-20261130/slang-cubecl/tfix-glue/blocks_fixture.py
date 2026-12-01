"""Référence CPU indépendante des entrées X0/X1/X2 de TemporalFix et padding complet de zone."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from fixture import job, poison, resize

frame_ids=(0,1,2,4,5,6)
times=np.array([-1,-0.66650390625,-0.333251953125,0.333251953125,0.66650390625,1],dtype='<f2')


def contract(w,h,half,native,stage):
    argv=[job/'blocks_probe','--layout',str(w),str(h),'half' if half else 'full','native' if native else 'planar',str(stage)]
    s=np.array([int(q) for q in subprocess.check_output(argv,text=True).split()],dtype='<u4')
    align=lambda n:(n+127)//128*128
    dims=[((w+d-1)//d,(h+d-1)//d) for d in (8,4,2)]
    outs=[((x+3)//4,(y+3)//4) for x,y in dims]
    xld=(16,32,32) if native else (15,26,26);yld=16 if native else 11
    cursor=align(4*w*h)+(align(3*w*h) if half else 0);offs=[]
    for x,y in dims:offs.append(cursor);cursor+=align(7*x*y)
    stride=cursor;cursor=128;xo=[];yo=[]
    for (x,y),(u,v),ld in zip(dims,outs,xld):
        xo.append(cursor);cursor+=align(6*x*y*ld)
        yo.append(cursor);cursor+=align(6*u*v*yld)
    conf_plane=dims[-1][0]*dims[-1][1]
    cursor+=align(6*(32 if native else 25)*conf_plane)+align(6*conf_plane)+align(6*(8 if native else 1)*conf_plane)
    if half:cursor+=align(3*w*h)
    expected=[stride,*offs,*xo,*yo,*[a for a,b in dims],*[b for a,b in dims],*[a for a,b in outs],*[b for a,b in outs],*xld,yld,native,half,stage,cursor]
    assert list(s)==expected
    return s,dims,outs,xld,yld


def stored(a,ld,native):
    # a est six supports × canaux × H × W. Les canaux natifs hors contenu sont zéro.
    if native:
        p=np.zeros((a.shape[0],ld,*a.shape[2:]),dtype='<f2');p[:,:a.shape[1]]=a
        return p.transpose(0,2,3,1).copy().view('<u2').ravel()
    assert a.shape[1]==ld
    return a.astype('<f2').view('<u2').ravel()


def pyramid(r,l,w,h):
    c,y,x=np.indices((7,h,w),dtype=np.int32)
    return ((((r*11+l*3+c*13+y*7+x*5)%61)-30)/32).astype('<f2')


def fake_y(l,w,h):
    k,c,y,x=np.indices((6,11,h,w),dtype=np.int32)
    a=(((k*5+c*7+x*3+y*11+l)%23)-11)/16
    # Flots variés : intérieur, fractions et voisinage des quatre bords, et totalement dehors.
    a[:,0]*=3;a[:,1]*=4
    a[0,0]-=3;a[1,1]+=3;a[2,0]+=6;a[3,1]-=4
    return a.astype('<f2')


def warp(source,flow):
    # source NCHW FP16, coordonnées absolues en pixels, et flot déjà arrondi en FP16.
    _,h,w=source.shape;F=np.float32
    yy,xx=np.indices((h,w),dtype=F)
    tx=np.clip(xx+flow[0].astype(F),-2,w+1);ty=np.clip(yy+flow[1].astype(F),-2,h+1)
    x0=np.floor(tx).astype(np.int64);y0=np.floor(ty).astype(np.int64)
    wx=tx-x0.astype(F);wy=ty-y0.astype(F)
    result=np.zeros_like(source,dtype=F)
    coverage=np.zeros((h,w),dtype=F)
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        x=x0+dx;y=y0+dy;valid=(x>=0)&(x<w)&(y>=0)&(y<h)
        weight=(wx if dx else F(1)-wx)*(wy if dy else F(1)-wy)
        weight=np.where(valid,weight,F(0));coverage+=weight
        result+=source[:,np.clip(y,0,h-1),np.clip(x,0,w-1)].astype(F)*weight
    return result.astype('<f2'), (int(np.sum(coverage==0)),int(np.sum((coverage>0)&(coverage<1))))


def concat(packs,l,prior=None,old_flow=None):
    w,h=packs[3][l].shape[2],packs[3][l].shape[1]
    out=np.zeros((6,15 if l==0 else 26,h,w),dtype='<f2');counts=[0,0]
    for k,r in enumerate(frame_ids):
        center=packs[3][l];support=packs[r][l]
        if l:
            # Résize vers le niveau précédent, ajoute le flot entrant uniquement à ce niveau,
            # second Resize en FP32, puis ×2 et conversion FP16 du flot avant le sampling.
            sw,sh=packs[3][l-1].shape[2],packs[3][l-1].shape[1]
            prev=resize(prior[k].astype(np.float32),sh,sw,np.float32)
            if l==2:prev[:2]+=old_flow[k].astype(np.float32)
            prev=resize(prev,h,w,np.float32)
            f=(2*np.float32(1)*prev[:2]).astype('<f2');out[k,24:26]=f
            out[k,15:24]=prev[2:].astype('<f2');support,n=warp(support,f)
            counts=[a+b for a,b in zip(counts,n)]
        out[k,0:3]=center[:3];out[k,3:6]=support[:3];out[k,6:10]=center[3:];out[k,10:14]=support[3:];out[k,14]=times[k]
    return out,counts


def fixture(w,h,half,native,stage):
    s,dims,outs,xlds,yld=contract(w,h,half,native,stage)
    packed=np.full((7,int(s[0])),poison,dtype='<u2');pyramids=[]
    for r in range(7):
        levels=[]
        for l,(x,y) in enumerate(dims):
            v=pyramid(r,l,x,y);offset=int(s[1+l]);packed[r,offset:offset+v.size]=v.view('<u2').ravel();levels.append(v)
        pyramids.append(levels)
    zone=np.full(int(s[29]),poison,dtype='<u2')
    x0,_=concat(pyramids,0)
    y0=fake_y(0,*outs[0]);x1,_=concat(pyramids,1,y0)
    y1=fake_y(1,*outs[1]); x2,n=concat(pyramids,2,y1,x1[:,24:26])
    without_residual,_=concat(pyramids,2,y1,np.zeros_like(x1[:,24:26]))
    assert np.any(without_residual[:,24:26]!=x2[:,24:26]) and np.any(without_residual[:,3:6]!=x2[:,3:6])
    # Les autres vues restent poison ou valeurs précédentes exactes ; aucun overwrite caché.
    def insert(a,slot,ld):
        u=stored(a,ld,native);o=int(s[slot]);zone[o:o+len(u)]=u
    if stage>=1:insert(x0,4,xlds[0]);insert(y0,7,yld)
    if stage>=2:insert(x1,5,xlds[1]);insert(y1,8,yld)
    ref=zone.copy();a=[x0,x1,x2][stage];o=int(s[4+stage]);u=stored(a,xlds[stage],native);ref[o:o+len(u)]=u
    if stage:_,n=concat(pyramids,stage,[y0,y1][stage-1],x1[:,24:26] if stage==2 else None)
    else:n=[0,0]
    assert not np.any(ref[o:o+len(u)]==poison)
    assert np.array_equal(ref[:o],zone[:o]) and np.array_equal(ref[o+len(u):],zone[o+len(u):])
    if native:
        nr=ref[o:o+len(u)].reshape(6,*a.shape[2:],xlds[stage]);assert np.all(nr[...,a.shape[1]:]==0)
    if stage:assert n[0]>0 and n[1]>0
    return s,packed,zone,ref,n


def save(folder,w,h,half,native,stage):
    s,p,z,r,n=fixture(w,h,half,native,stage);folder.mkdir()
    for name,v in [('shape.u32',s),('packs.f16',p),('zone.f16',z),('zone.ref.f16',r)]:v.tofile(folder/name)
    result={'w':w,'h':h,'half':half,'native':native,'stage':stage,'zone_codes':int(r.size),
            'warp_completely_outside':n[0],'warp_partially_outside':n[1],
            'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.iterdir()}}
    (folder/'manifest.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--self-test',action='store_true');a.add_argument('--out',type=Path)
    a.add_argument('--w',type=int,default=34);a.add_argument('--h',type=int,default=26);a.add_argument('--full',action='store_true')
    a.add_argument('--native',action='store_true');a.add_argument('--stage',type=int,choices=(0,1,2),default=2);p=a.parse_args()
    if p.self_test:
        for w,h in ((22,18),(34,26),(64,48)):
            for half in (True,False):
                for native in (False,True):
                    for stage in (0,1,2):
                        s,_,_,r,n=fixture(w,h,half,native,stage);print('CPU',w,h,half,native,stage,r.size,n,flush=True)
            for stage in (0,1,2):
                a,_,_,rp,_=fixture(w,h,True,False,stage);b,_,_,rn,_=fixture(w,h,True,True,stage)
                x,y=int(a[10+stage]),int(a[13+stage]);ldp,ldn=int(a[22+stage]),int(b[22+stage]);op,on=int(a[4+stage]),int(b[4+stage]);
                planar=rp[op:op+6*ldp*x*y].reshape(6,ldp,y,x)
                native=rn[on:on+6*ldn*x*y].reshape(6,y,x,ldn).transpose(0,3,1,2)
                assert np.array_equal(planar,native[:,:ldp]) and np.all(native[:,ldp:]==0)
        for native in (False,True):
            for stage in (0,1,2):contract(960,540,True,native,stage)
        print('CPU PASS: 36 fixtures + 6 layouts réel, aucun GPU')
    else:
        if not p.out:a.error('--out requis')
        save(p.out,p.w,p.h,not p.full,p.native,p.stage)
