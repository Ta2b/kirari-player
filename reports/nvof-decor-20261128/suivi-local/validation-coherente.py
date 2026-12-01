"""Oracle t réel sur trois sources ; qualification préalable à un transport régional homogène.

On prédit la vraie source au milieu avec ses voisines et les deux affines
indépendantes, pas avec l'image RIFE. Les seuils de diagnostic 4/12 RGB
sont fixés avant le résultat (mêmes codes que la garde, mais preuve par région).
"""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).parent
def load(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

rec=load('composition','composition-span-grillage.py');analytic=load('photometrie','photometrie-grillage.py')
ROOT=rec.ROOT;BT709=rec.BT709


def affine(c,scale=4):
    lin=np.array([[1+c[1]/480,c[2]/480],[c[4]/480,1+c[5]/480]])
    off=np.array([c[0],c[3]])-(lin-np.eye(2))@np.array([480,270])
    # Repère des centres continus, en pixels de sortie.
    return lin,off*scale


def inv(m):
    a=np.linalg.inv(m[0]);return a,-a@m[1]


def compose(a,b):return a[0]@b[0],a[0]@b[1]+a[1]


def coords(m,P,shape,offset=(0,0)):
    q=m[0]@P+m[1][:,None];q-=np.array(offset)[:,None];return (q-.5).reshape(2,*shape)


def metrics(pred,truth):
    p=np.clip(pred,0,255);q=np.clip(truth,0,255);d=p-q;r=np.max(abs(d),axis=-1);y=abs(d@BT709)
    a=p@BT709;b=q@BT709;aa=a-a.mean();bb=b-b.mean()
    return {'mean_RGB':float(r.mean()),'p95_RGB':float(np.percentile(r,95)),'p99_RGB':float(np.percentile(r,99)),
            'mean_Y':float(y.mean()),'p95_Y':float(np.percentile(y,95)),
            'corr_Y':float((aa*bb).mean()/max(np.sqrt(np.mean(aa*aa)*np.mean(bb*bb)),1e-6)),
            'pass_RGB':bool(r.mean()<=4 and np.percentile(r,95)<=12)}


def bandwidth(image):
    y=image@BT709;h,w=y.shape;v=(y-y.mean())*np.hanning(h)[:,None]*np.hanning(w)[None,:]
    p=abs(np.fft.rfft2(v))**2;fx=np.fft.rfftfreq(w)[None,:];fy=np.fft.fftfreq(h)[:,None];r=np.sqrt(fx*fx+fy*fy)
    return float(p[r>.35].sum()/max(p.sum(),1e-10)*100)


def summary(rows):
    return {k:{'median':float(np.median([v[k] for v in rows])),'max':float(np.max([v[k] for v in rows]))} for k in rows[0] if isinstance(rows[0][k],(int,float,bool))}


def actual():
    data=np.genfromtxt('/tmp/nia-decor/masque-fin/baseline/ref.tsv',names=True,delimiter='\t');ms=[affine([r[f'm{k}'] for k in range(6)]) for r in data]
    xx0,xx1,yy0,yy1=180,630,1710,2010;y,x=np.mgrid[yy0:yy1,xx0:xx1];P=np.stack([x.ravel()+.5,y.ravel()+.5]);offset=(0,1408)
    frames={i:np.load(ROOT/f'f{i}-span.npy')*255 for i in range(31,44)}
    results=[];patches=[];anchor_to=(np.eye(2),np.zeros(2));anchor=frames[31]
    for i in range(32,43):
        anchor_to=compose(ms[i-1],anchor_to)
        a=rec.sample(frames[i-1],coords(inv(ms[i-1]),P,x.shape,offset));b=rec.sample(frames[i+1],coords(ms[i],P,x.shape,offset));truth=frames[i][yy0-1408:yy1-1408,xx0:xx1]
        old=rec.sample(anchor,coords(inv(anchor_to),P,x.shape,offset));g=(a+b)*.5
        record={'frame':i,'G':metrics(g,truth),'A_seul':metrics(a,truth),'B_seul':metrics(b,truth),'ancre31':metrics(old,truth),
                'source_pair':metrics(a,b),'nyquist':bandwidth(truth)};results.append(record)
        for row in range(yy0//64+1,yy1//64):
            for col in range(xx0//64+1,xx1//64):
                rr=slice(row*64-yy0,(row+1)*64-yy0);cc=slice(col*64-xx0,(col+1)*64-xx0)
                patches.append(dict(frame=i,row=row,col=col,**metrics(g[rr,cc],truth[rr,cc])))
    count=len(patches);passed=sum(p['pass_RGB'] for p in patches)
    groups={}
    for p in patches:groups.setdefault((p['row'],p['col']),[]).append(p)
    stable=sum(all(p['pass_RGB'] for p in s) for s in groups.values());three=sum(all(p['pass_RGB'] for p in s[-3:]) for s in groups.values())
    return {'whole':{k:summary([r[k] for r in results]) for k in ['G','A_seul','B_seul','ancre31','source_pair']},
            'nyquist':summary([{'energy':r['nyquist']} for r in results]),'patches':{'count':count,'pass':passed,'all_11':stable,'last_3':three,'total_positions':len(groups)},'frames':results,'all_patches':patches}


def synthetic():
    w,h=192,128;y,x=np.mgrid[20:h-20,20:w-20];out=[]
    for profile,n,dx in [('gaussian',8,5.9026),('narrow',8,5.9026),('step',8,5.9026),('narrow',1,5.9026),('step',1,5.9026),('narrow',1,6.),('step',1,6.)]:
        observed=[];oracle=[];between=[];band=[]
        for phase in np.arange(8)/8:
            images=[analytic.render(w,h,i*dx,phase,n,profile) for i in range(5)]
            for i in range(1,4):
                a=rec.sample(images[i-1],(x-dx,y));b=rec.sample(images[i+1],(x+dx,y));g=(a+b)*.5
                source=images[i][y,x];observed.append(metrics(g,source));truth=analytic.render(w,h,i*dx,phase,8,profile)[y,x];oracle.append(metrics(g,truth));band.append(bandwidth(source))
                # Vrai instant nouveau, non entier même quand dx est entier entre sources.
                t=3/7;aa=rec.sample(images[i],(x-t*dx,y));bb=rec.sample(images[i+1],(x+(1-t)*dx,y))
                mid=(1-t)*aa+t*bb;target=analytic.render(w,h,(i+t)*dx,phase,8,profile)[y,x];between.append(metrics(mid,target))
        out.append(dict(profile=profile,supersample=n,dx=dx,heldout_observed=summary(observed),heldout_oracle=summary(oracle),new_oracle=summary(between),
                        observed_pass=sum(r['pass_RGB'] for r in observed),new_pass=sum(r['pass_RGB'] for r in between),n=len(observed),nyquist_median=float(np.median(band))))
    return out


if __name__=='__main__':
    if '--actual' in sys.argv:
        a=actual();(ROOT/'coherente-actual.json').write_text(json.dumps(a,indent=2)+'\n')
        print(json.dumps({k:v for k,v in a.items() if k not in ('frames','all_patches')},indent=2),flush=True)
    else:
        s=synthetic();(ROOT/'coherente-synthetic.json').write_text(json.dumps(s,indent=2)+'\n')
        for r in s:print(r['profile'],r['supersample'],r['dx'],'heldout',r['observed_pass'],'/',r['n'],'new',r['new_pass'],'mean',r['new_oracle']['mean_RGB']['median'],'p95',r['new_oracle']['p95_RGB']['median'],'Nyquist',r['nyquist_median'],flush=True)
