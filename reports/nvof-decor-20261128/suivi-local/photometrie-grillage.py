"""Pourquoi le guard refuse le grillage : RGB natif et oracle analytique anti-aliasé.

Diagnostic hors lecteur, aucun seuil modifié. Coordonnées en indices de centres.
"""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path.cwd()/'tools/bench/qualite/scene_secondary_spike'))
from guard import cubic

OUT = Path('/tmp/nia-decor/deux-locaux/photometrie-grillage.json')
BT709 = np.array([.2126, .7152, .0722])


def box(p, r):
    z = np.pad(p, ((r,r),(r,r)) + ((0,0),)*(p.ndim-2), mode='edge')
    s = np.pad(z, ((1,0),(1,0)) + ((0,0),)*(p.ndim-2)).cumsum(0).cumsum(1)
    n = 2*r+1
    return (s[n:,n:]-s[:-n,n:]-s[n:,:-n]+s[:-n,:-n])/(n*n)


def warp(rgb, x, y):
    return np.stack([cubic(rgb[:,:,k],x,y) for k in range(3)],axis=-1)


def stats(a,b,truth=None):
    d = a-b
    yr = np.clip((abs(d@BT709)-4)/8,0,1)
    rr = np.clip((np.max(abs(d),axis=-1)-4)/8,0,1)
    result={'Y':float(yr.mean()*100),'RGB':float(rr.mean()*100)}
    # Une preuve photométrique à l'échelle 3/5/7 : mesurer l'accord RGB sans annuler le vrai contour par décret.
    for r in [1,2,3]:
        low = np.max(abs(box(d,r)),axis=-1)
        weak = np.max(box(abs(d),r),axis=-1)  # contrôle négatif : une moyenne de module ne s'annule pas.
        pass_low = low<=4
        suspect = (yr>=.5)&pass_low
        result[f'low{r}_RGB'] = float(np.clip((low-4)/8,0,1).mean()*100)
        result[f'absavg{r}_RGB'] = float(np.clip((weak-4)/8,0,1).mean()*100)
        result[f'raw_Y_reject_low{r}_pass'] = float(suspect.mean()*100)
        if truth is not None and suspect.any():
            e=np.max(abs((a+b)*.5-truth),axis=-1)
            result[f'raw_Y_reject_low{r}_p95_oracle']=float(np.percentile(e[suspect],95))
            result[f'raw_Y_reject_low{r}_mae_oracle']=float(e[suspect].mean())
    grad=np.zeros(a.shape[:2]);grad[:,:-1]+=abs(np.diff(a@BT709,axis=1));grad[:-1,:]+=abs(np.diff(a@BT709,axis=0))
    bad=yr>=.5
    if bad.any() and (~bad).any():
        result['gradient_raw_rejet_med']=float(np.median(grad[bad]));result['gradient_raw_accepte_med']=float(np.median(grad[~bad]))
    if truth is not None:
        e=np.max(abs((a+b)*.5-truth),axis=-1)
        result['oracle_mae']=float(e.mean());result['oracle_p95']=float(np.percentile(e,95));result['oracle_max']=float(e.max())
        if bad.any():result['oracle_raw_rejet_p95']=float(np.percentile(e[bad],95))
    return result


def render(w,h,dx,phase,n=8,profile='gaussian'):
    """Grillage analytique à deux diagonales ; fréquences x≈0,0675, y≈±.067 source."""
    y,x=np.mgrid[:h,:w]
    acc=np.zeros((h,w),float)
    # Exactitude de l'oracle discrétisé testée contre n=16 dans main.
    for sy in (np.arange(n)+.5)/n-.5:
        for sx in (np.arange(n)+.5)/n-.5:
            u=.0675*(x+sx-dx)+phase;v=.067*(y+sy)
            d1=abs((u+v+.5)%1-.5);d2=abs((u-v+.5)%1-.5)
            if profile=='gaussian':
                a=np.exp(-.5*(d1/.045)**2);b=np.exp(-.5*(d2/.045)**2)
            elif profile=='narrow':
                a=np.exp(-.5*(d1/.022)**2);b=np.exp(-.5*(d2/.022)**2)
            else:
                a=d1<.045;b=d2<.045
            acc+=1-(1-a)*(1-b)
    return np.clip(np.round(np.array([32,26,18])+acc[:,:,None]/(n*n)*np.array([181,162,133])),0,255)


def synthetic(profile='gaussian',n=8):
    w,h=320,192; yy,xx=np.mgrid[12:h-12,12:w-12]
    out=[];dx=5.9026
    for phase in np.arange(16)/16:
        a,b=[render(w,h,d,phase,n,profile) for d in [0,dx]]
        # La vraie image à t provient toujours de la géométrie anti-aliasée, même si A/B sont échantillonnées au point.
        t=render(w,h,dx/2,phase,8,profile)
        truth=t[yy,xx]
        aa=warp(a,xx-dx/2,yy);bb=warp(b,xx+dx/2,yy)
        r=stats(aa,bb,truth);r['phase']=float(phase);out.append(r)
    return out


def real():
    src=np.memmap('/tmp/nia-decor/masque-fin/nia1920.rgb',np.uint8,mode='r',shape=(145,1080,1920,3))
    rows=np.genfromtxt('/tmp/nia-decor/deux-locaux/nia7-local-gap/ref.tsv',names=True,delimiter='\t')
    y,x=np.mgrid[850:1000,80:720]    # Grillage intérieur, loin de l'actrice.
    points=np.stack([(.5+x.ravel())/2,(.5+y.ravel())/2]);out=[]
    for pair in range(14,120):
        m=[rows[pair][f'a{k}'] for k in range(6)];s=480.
        linear=np.array([[1+m[1]/s,m[2]/s],[m[4]/s,1+m[5]/s]]);offset=np.array([m[0],m[3]])-(linear-np.eye(2))@np.array([480,270])
        inv=np.linalg.inv(np.eye(2)+.5*(linear-np.eye(2)))
        aa=inv@(points-.5*offset[:,None]);bb=linear@aa+offset[:,None]
        ax,ay=(2*aa-.5).reshape(2,*x.shape);bx,by=(2*bb-.5).reshape(2,*x.shape)
        wa,wb=warp(src[pair],ax,ay),warp(src[pair+1],bx,by)
        r=stats(wa,wb);r['pair']=pair;out.append(r)
    return out


def summary(rows):
    return {k:{'median':float(np.median([r[k] for r in rows if k in r])), 'max':float(np.max([r[k] for r in rows if k in r]))} for k in rows[0] if k not in ('pair','phase')}


if __name__=='__main__':
    if '--alias-only' in sys.argv:
        variants={}
        for profile,n in [('narrow',8),('step',8),('narrow',1),('step',1)]:
            variants[f'{profile}_{n}']=summary(synthetic(profile,n))
        OUT.with_name('photometrie-alias.json').write_text(json.dumps(variants,indent=2)+'\n')
        for k,v in variants.items():print(k,', '.join(f'{key}={val["median"]:.3f}' for key,val in v.items()),flush=True)
        raise SystemExit
    syn=synthetic(); actual=real()
    truth8=render(320,192,2.9513,.17,8);truth16=render(320,192,2.9513,.17,16)
    result={'synthetic':summary(syn),'actual':summary(actual), 'oracle_supersampling_8_16_max':float(np.max(abs(truth8-truth16))), 'all_synthetic':syn,'all_real':actual}
    OUT.write_text(json.dumps(result,indent=2)+'\n')
    for name in ('synthetic','actual'):
        print(name, ', '.join(f'{k}={v["median"]:.3f} (max {v["max"]:.3f})' for k,v in result[name].items()),flush=True)
    print('oracle 8 vs 16 max',result['oracle_supersampling_8_16_max'])
