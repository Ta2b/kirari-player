"""Challengers de reconstruction, seuil RGB 4/12 inchangé : CPU exclusivement."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('validation',HERE/'validation-coherente.py');v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
rec=v.rec;analytic=v.analytic;ROOT=v.ROOT


def lanczos(rgb,q,r=3,bounded=True):
    x,y=q;h,w=rgb.shape[:2];x=np.clip(x,0,w-1);y=np.clip(y,0,h-1);ix=x.astype(int);iy=y.astype(int)
    out=np.zeros((*x.shape,3),float);total=np.zeros(x.shape,float)
    for dy in range(-r+1,r+1):
        oy=y-(iy+dy);wy=np.sinc(oy)*np.sinc(oy/r);j=np.clip(iy+dy,0,h-1)
        if not np.any(abs(wy)>1e-10):continue
        line=np.zeros_like(out);norm=np.zeros_like(total)
        for dx in range(-r+1,r+1):
            ox=x-(ix+dx);wx=np.sinc(ox)*np.sinc(ox/r);i=np.clip(ix+dx,0,w-1)
            line+=rgb[j,i]*wx[:,:,None];norm+=wx
        out+=line*wy[:,:,None];total+=norm*wy
    out/=np.where(abs(total)>1e-9,total,1.)[:,:,None]
    if bounded:
        b=[rgb[np.minimum(iy+dy,h-1),np.minimum(ix+dx,w-1)] for dy in (0,1) for dx in (0,1)]
        out=np.clip(out,np.minimum.reduce(b),np.maximum.reduce(b))
    return out


def sampler(name):
    if name=='cubic':return rec.sample
    radius=int(name[1]);bounded=name.endswith('b')
    return lambda rgb,coords:lanczos(rgb,coords,radius,bounded)


def synth():
    w,h=192,128;y,x=np.mgrid[20:h-20,20:w-20];t=3/7;out=[]
    for profile,n,dx in [('gaussian',8,5.9026),('narrow',8,5.9026),('step',8,5.9026),('narrow',1,5.9026),('step',1,6.)]:
        results={m:[] for m in ['cubic','L3b','L4b','L6b','L4u']}
        for phase in np.arange(8)/8:
            a=analytic.render(w,h,0,phase,n,profile);b=analytic.render(w,h,dx,phase,n,profile);truth=analytic.render(w,h,t*dx,phase,8,profile)[y,x]
            for m in results:
                s=sampler(m);aa=s(a,(x-t*dx,y));bb=s(b,(x+(1-t)*dx,y));g=(1-t)*aa+t*bb
                results[m].append(v.metrics(g,truth))
        out.append(dict(profile=profile,n=n,dx=dx,methods={m:v.summary(z) for m,z in results.items()}))
    return out


def actual():
    data=np.genfromtxt('/tmp/nia-decor/masque-fin/baseline/ref.tsv',names=True,delimiter='\t');ms=[v.affine([r[f'm{k}'] for k in range(6)]) for r in data]
    y,x=np.mgrid[1710:2010:2,180:630:2];P=np.stack([x.ravel()+.5,y.ravel()+.5]);offset=(0,1408)
    frames={i:np.load(ROOT/f'f{i}-span.npy')*255 for i in range(31,44)}
    result={name:[] for name in ['cubic','L3b','L4b','L6b','L4u','multi4_cubic','multi6_cubic','multi4_L4b']}
    for i in range(34,41):
        a=ms[i-1];b=ms[i];truth=frames[i][y-1408,x];qa=v.coords(v.inv(a),P,x.shape,offset);qb=v.coords(b,P,x.shape,offset)
        for name in ['cubic','L3b','L4b','L6b','L4u']:
            s=sampler(name);ga=s(frames[i-1],qa);gb=s(frames[i+1],qb);result[name].append(v.metrics((ga+gb)*.5,truth))
        for count,method,name in [(2,'cubic','multi4_cubic'),(3,'cubic','multi6_cubic'),(2,'L4b','multi4_L4b')]:
            s=sampler(method);prev=(np.eye(2),np.zeros(2));nxt=(np.eye(2),np.zeros(2));samples=[]
            for j in range(1,count+1):
                prev=v.compose(prev,ms[i-j]);nxt=v.compose(ms[i+j-1],nxt)
                samples.append(s(frames[i-j],v.coords(v.inv(prev),P,x.shape,offset)))
                samples.append(s(frames[i+j],v.coords(nxt,P,x.shape,offset)))
            # Cibles avant/après sur l'image vraie, jamais celle-ci dans l'estimation.
            result[name].append(v.metrics(np.mean(samples,axis=0),truth))
    return {name:v.summary(s) for name,s in result.items()}


if __name__=='__main__':
    if '--actual' in sys.argv:
        r=actual();(ROOT/'reconstruction-actual.json').write_text(json.dumps(r,indent=2)+'\n')
        for name,s in r.items():print(name,'mean',s['mean_RGB']['median'],'p95',s['p95_RGB']['median'],'corr',s['corr_Y']['median'],'pass max',s['pass_RGB']['max'],flush=True)
    else:
        r=synth();(ROOT/'reconstruction-synth.json').write_text(json.dumps(r,indent=2)+'\n')
        for s in r:
            print(s['profile'],s['n'],s['dx'],[(name,round(z['mean_RGB']['median'],2),round(z['p95_RGB']['median'],2),z['pass_RGB']['median']) for name,z in s['methods'].items()],flush=True)
