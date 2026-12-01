"""Challenger local à la caméra déjà exacte sur son oracle luma : ajustement RGB source.

12 fenêtres indépendantes, petites corrections robustes au sous-pixel ; on ne les
utilise pas pour le lecteur ni comme vérité temporelle.
"""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path.cwd()/'tools/bench/qualite/scene_secondary_spike'))
from guard import cubic

ROOT=Path('/tmp/nia-decor/deux-locaux')
BT709=np.array([.2126,.7152,.0722])


def sample(rgb,x,y):return np.stack([cubic(rgb[:,:,c],x,y) for c in range(3)],axis=-1)


def score(a,b):
    d=a-b;y=abs(d@BT709);r=np.max(abs(d),axis=-1)
    return float(np.clip((y-4)/8,0,1).mean()*100),float(np.clip((r-4)/8,0,1).mean()*100),float(np.mean(y))


def fit(a,b,ax,ay,bx,by):
    d=np.zeros(2);base=sample(a,ax,ay),sample(b,bx,by);aa=a@BT709;bb=b@BT709
    for _ in range(7):
        xa,ya=ax-d[0]/2,ay-d[1]/2;xb,yb=bx+d[0]/2,by+d[1]/2
        e=cubic(aa,xa,ya)-cubic(bb,xb,yb)
        gx=-.5*(cubic(aa,xa+.5,ya)-cubic(aa,xa-.5,ya)+cubic(bb,xb+.5,yb)-cubic(bb,xb-.5,yb))
        gy=-.5*(cubic(aa,xa,ya+.5)-cubic(aa,xa,ya-.5)+cubic(bb,xb,yb+.5)-cubic(bb,xb,yb-.5))
        g=np.column_stack([gx.ravel(),gy.ravel()]);e=e.ravel();weights=np.minimum(1,3/(abs(e)+1e-6))
        lhs=g.T@(g*weights[:,None])+np.eye(2)*1e-6;rhs=-g.T@(e*weights)
        step=np.clip(np.linalg.solve(lhs,rhs),-.2,.2);d=np.clip(d+step,-.75,.75)
        if np.linalg.norm(step)<1e-5:break
    after=sample(a,ax-d[0]/2,ay-d[1]/2),sample(b,bx+d[0]/2,by+d[1]/2)
    return d,score(*base),score(*after)


def main():
    src=np.memmap('/tmp/nia-decor/masque-fin/nia1920.rgb',np.uint8,mode='r',shape=(145,1080,1920,3))
    rows=np.genfromtxt(ROOT/'nia7-local-gap'/'ref.tsv',names=True,delimiter='\t');out=[]
    stride=int(sys.argv[1]) if len(sys.argv)>1 else 4  # témoin réparti sur le plan, 27 paires/324 fenêtres
    for pair in range(14,120,stride):
        m=[rows[pair][f'a{k}'] for k in range(6)];s=480.
        linear=np.array([[1+m[1]/s,m[2]/s],[m[4]/s,1+m[5]/s]]);offset=np.array([m[0],m[3]])-(linear-np.eye(2))@np.array([480,270]);inverse=np.linalg.inv(np.eye(2)+.5*(linear-np.eye(2)))
        a,b=np.array(src[pair,834:1016,64:736],float),np.array(src[pair+1,834:1016,64:736],float)
        for row in range(3):
            for col in range(4):
                y,x=np.mgrid[850+50*row:900+50*row:2,80+160*col:240+160*col:2]
                p=np.stack([(.5+x.ravel())/2,(.5+y.ravel())/2]);aa=inverse@(p-.5*offset[:,None]);bb=linear@aa+offset[:,None]
                ax,ay=(2*aa-.5-np.array([64,834])[:,None]).reshape(2,*x.shape);bx,by=(2*bb-.5-np.array([64,834])[:,None]).reshape(2,*x.shape)
                d,before,after=fit(a,b,ax,ay,bx,by)
                out.append(dict(pair=pair,col=col,row=row,dx=float(d[0]),dy=float(d[1]),beforeY=before[0],afterY=after[0],beforeRGB=before[1],afterRGB=after[1],beforeMAE=before[2],afterMAE=after[2]))
    summary={k:{'median':float(np.median([a[k] for a in out])),'p95':float(np.percentile([a[k] for a in out],95)),'rms':float(np.sqrt(np.mean([a[k]**2 for a in out])))} for k in out[0] if k not in ('pair','col','row')}
    (ROOT/'affinage-rgb-grillage.json').write_text(json.dumps({'summary':summary,'samples':out},indent=2)+'\n')
    for k,v in summary.items():print(k,v,flush=True)


if __name__=='__main__':main()
