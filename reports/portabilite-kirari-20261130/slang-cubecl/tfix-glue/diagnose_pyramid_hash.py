"""CPU-only: identifier l'arithmétique possible du digest 34x26-half rouge.

Ce n'est ni une nouvelle référence ni un filtre de qualification. Le digest GPU
est figé avant cette analyse ; aucune donnée brute n'est conservée par le banc historique.
"""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import fixture as f

F=np.float32
TARGET='979af9787d854de30399c4312c4e52be601b9a619c941e7ee02c24d7e4297924'


def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def fma(a,b,c):return (np.asarray(a,dtype=np.float64)*np.asarray(b,dtype=np.float64)+np.asarray(c,dtype=np.float64)).astype(F)
def ratios(n,m):
    r=F(n)/F(m);values={'division':r,'recip_mul':F(n)*F(F(1)/F(m))}
    for sign in (-1,1):
        cur=r
        for i in range(1,4):
            cur=np.nextafter(cur,F(np.inf if sign>0 else -np.inf));values[f'{sign*i:+}ulp']=cur
    # Éliminer les valeurs identiques sans perdre le premier nom de formulation.
    unique={}
    for k,v in values.items():unique.setdefault(int(v.view(np.uint32)),(k,v))
    return list(unique.values())


def resize(v,lh,lw,rx,ry,coord_fma=False,row_fma=0,last_fma=0):
    def axis(n,m,r):
        pos=np.arange(m,dtype=F)+F(.5)
        q=fma(pos,r,F(-.5)) if coord_fma else pos*r-F(.5)
        q=np.clip(q,F(0),F(n-1));a=q.astype(np.int64)
        return a,np.minimum(a+1,n-1),q-a.astype(F)
    def lerp(a,b,w,mode):
        if mode==1:return fma(b,w,a*(F(1)-w))
        if mode==2:return fma(a,F(1)-w,b*w)
        return a*(F(1)-w)+b*w
    y0,y1,wy=axis(v.shape[1],lh,ry);x0,x1,wx=axis(v.shape[2],lw,rx)
    a=v[:,y0[:,None],x0];b=v[:,y0[:,None],x1];c=v[:,y1[:,None],x0];d=v[:,y1[:,None],x1]
    return lerp(lerp(a,b,wx,row_fma),lerp(c,d,wx,row_fma),wy[:,None],last_fma).astype('<f2').view('<u2').ravel()


def main():
    w,h=34,26;shape,raw,ref,_=f.arrays(w,h,True)
    image=f.numerators(3,h*2,w*2,1).reshape(3,h,2,w,2).sum(axis=(2,4));traits=f.numerators(4,h,w,4)
    blur=f.blur_integer(np.concatenate([image,4*traits]));v=blur.astype(F)/F(32768)
    exact=ref.copy();spans=[];candidates=[];uniform={}
    for s,off in zip((8,4,2),shape[4:7]):
        lh,lw=(h+s-1)//s,(w+s-1)//s;off=int(off);n=7*lh*lw;span=slice(off,off+n);spans.append(span)
        exact[span]=f.resize(blur.astype(np.float64)/32768,lh,lw,np.float64).astype('<f2').view('<u2').ravel()
        table={};raw_ratio_x=F(w)/F(lw);raw_ratio_y=F(h)/F(lh)
        for (xn,x),(yn,y),cf,rf,lf in itertools.product(ratios(w,lw),ratios(h,lh),(False,True),range(3),range(3)):
            out=resize(v,lh,lw,x,y,cf,rf,lf);bad=int(np.count_nonzero(out!=ref[span]))
            if bad<=4:
                key=out.tobytes();entry=table.setdefault(key,{'codes':out,'bad':bad,'params':[]})
                entry['params'].append((xn,yn,cf,rf,lf))
        candidates.append(list(table.values()))
        for cf,rf,lf in itertools.product((False,True),range(3),range(3)):
            arr=uniform.setdefault((cf,rf,lf),ref.copy());arr[span]=resize(v,lh,lw,raw_ratio_x,raw_ratio_y,cf,rf,lf)
        print('level',s,'distinct candidates with <=4 diff',len(table),flush=True)
    print('oracle',digest(ref),'GPU',TARGET,'FP64',digest(exact),'FP64 mismatches',int(np.count_nonzero(exact!=ref)))
    for mode,a in uniform.items():print('uniform divide coord_fma,row_fma,last_fma',mode,'bad',int(np.count_nonzero(a!=ref)),'sha',digest(a))
    test=ref.copy();tried=0;matches=[]
    for combination in itertools.product(*candidates):
        if sum(x['bad'] for x in combination)!=4:continue
        for span,c in zip(spans,combination):test[span]=c['codes']
        tried+=1
        if digest(test)==TARGET:
            delta=[]
            for s,span,c in zip((8,4,2),spans,combination):
                baseline=ref[span];bad=np.where(c['codes']!=baseline)[0];lh,lw=(h+s-1)//s,(w+s-1)//s
                for i in bad:delta.append({'level':s,'index':int(i),'channel':int(i)//(lh*lw),'y':int(i)%(lh*lw)//lw,'x':int(i)%lw,'ref_u16':int(baseline[i]),'candidate_u16':int(c['codes'][i])})
            matches.append({'explanations_per_level':[c['params'] for c in combination],'delta':delta})
    print('tested combinations',tried,'matches',len(matches),flush=True)
    for m in matches:print(json.dumps(m))


if __name__=='__main__':main()
