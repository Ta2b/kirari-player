"""Preuve CPU contrastive de la propriété du plan rapide (pas un port lecteur).

Une cellule doit vérifier sa propre affine en RGB, réfuter les deux
hypothèses concurrentes (autre plan et pose tenue), et le faire en deux
directions et sur deux paires. Les gardes de rendu et de balayage restent.
"""
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path.cwd()/'tools/bench/qualite/scene_secondary_spike'))
from guard import bilinear

SIDE=8
STRIDE=2
GOOD=.9  # complément de kMovingShare=0.1
BAD=.25  # couverture kCheckCover existante
BT709=np.array([.2126,.7152,.0722])
ROOT=Path('/tmp/nia-decor/deux-locaux')
RELATIVE='--relative' in sys.argv


def box(p,r):
    if not r:return p
    z=np.pad(p,((r,r),(r,r),(0,0)),mode='edge')
    s=np.pad(z,((1,0),(1,0),(0,0))).cumsum(0).cumsum(1)
    n=2*r+1
    return (s[n:,n:]-s[:-n,n:]-s[n:,:-n]+s[:-n,:-n])/(n*n)


def affine(model,w,h):
    a,b,c,d,e,f=model;s=.5*max(w,h)
    matrix=np.array([[1+b/s,c/s],[e/s,1+f/s]])
    offset=np.array([a,d])-(matrix-np.eye(2))@np.array([w*.5,h*.5])
    return matrix,offset


def translate(dx,dy=0):return np.array([dx,0,0,dy,0,0])


def inv(m):
    linear,offset=m;a=np.linalg.inv(linear)
    return a,-a@offset


def moved(m,points):
    return (m[0]@points+m[1][:,None])


def sample(rgb,x,y):return np.stack([bilinear(rgb[:,:,c],x,y) for c in range(3)],axis=-1)


def gate(m,x,y,side,ox=0,oy=0):
    return np.clip(2*bilinear(m,(x-ox)/side-.5,(y-oy)/side-.5)-1,0,1)*((x>=ox)&(y>=oy)&(x<ox+m.shape[1]*side)&(y<oy+m.shape[0]*side))


class Zone:
    def __init__(self,x0,y0,x1,y1):
        assert (x1-x0)%SIDE==(y1-y0)%SIDE==0
        self.x0,self.y0=x0,y0;self.rows=(y1-y0)//SIDE;self.cols=(x1-x0)//SIDE
        self.y,self.x=np.mgrid[y0+.5:y1:STRIDE,x0+.5:x1:STRIDE]
        self.points=np.stack([self.x.ravel(),self.y.ravel()]);self.vshape=self.x.shape

    def fractions(self,v):
        return v.reshape(self.rows,SIDE//STRIDE,self.cols,SIDE//STRIDE).mean(axis=(1,3))

    def residual(self,ref,target,model):
        shape=self.vshape
        p=moved(model,self.points).reshape(2,*shape);x,y=p[0]-.5,p[1]-.5
        valid=(x>=0)&(x<=target.shape[1]-1)&(y>=0)&(y<=target.shape[0]-1)
        a=sample(ref,self.x-.5,self.y-.5);b=sample(target,x,y)
        d=np.max(abs(a-b),axis=-1)
        return d,valid

    def evidence(self,ref,target,own,other):
        identity=(np.eye(2),np.zeros(2))
        d,v=self.residual(ref,target,own)
        do,vo=self.residual(ref,target,other)
        di,vi=self.residual(ref,target,identity)
        # Ne rien attribuer si les deux hypothèses marchent (aplat/pose tenue).
        resolved=(self.fractions((do>=12)&vo)>=BAD)&(self.fractions((di>=12)&vi)>=BAD)
        if RELATIVE:
            # La comparaison de propriété est une preuve de mouvement, pas une détente de la garde de rendu.
            # Le modèle doit expliquer au moins la moitié de l'écart concurrent (kLightKept=0.5),
            # sur des pixels effectivement visibles. Le seuil RGB de composition demeure 4/12.
            coverage=self.fractions(v&vo&vi)>=GOOD
            good=self.fractions(d*(v&vo&vi));comp=self.fractions(do*(v&vo&vi));zero=self.fractions(di*(v&vo&vi))
            stable=coverage&(good<=.5*np.minimum(comp,zero));unique=resolved
        else:
            stable=self.fractions((d<=4)&v)>=GOOD;unique=resolved
        return stable,stable&unique

    def ownership(self,prev,a,b,ma,mb,pa,pb):
        sf,uf=self.evidence(a,b,ma,mb);sp,up=self.evidence(a,prev,inv(pa),inv(pb));sb,ub=self.evidence(b,a,inv(ma),inv(mb))
        owned_a=uf&up;owned_b=ub
        # À l'instant milieu, les deux pixels sources doivent eux-mêmes appartenir à leur plan.
        half=(np.eye(2)+.5*(ma[0]-np.eye(2)),.5*ma[1])
        x,y=moved(inv(half),self.points).reshape(2,*self.vshape);bx,by=moved(ma,np.stack([x.ravel(),y.ravel()])).reshape(2,*self.vshape)
        g=np.minimum(gate(owned_a,x,y,SIDE,self.x0,self.y0),gate(owned_b,bx,by,SIDE,self.x0,self.y0))
        return g,owned_a,owned_b,(sf,sp,sb),(uf,up,ub)


def analytical_background(w,h,dx,slow=0.):
    y,x=np.mgrid[:h,:w];x=x.astype(float)-dx
    # Traits non isolés et texture périodique ; le vrai transport est connu.
    fast=.5+.24*np.sin(.77*x+.65*y)+.24*np.sin(.79*x-.54*y)
    return np.clip(np.stack([30+180*fast,20+145*fast,15+120*fast],axis=-1),0,255)


def synthetic_frame(w,h,dx,actor_center,actor_color=None,flat=False):
    y,x=np.mgrid[:h,:w];a=analytical_background(w,h,dx)
    if flat:a[:]=np.array([70.,80.,90.])
    if actor_center is None:return a,np.zeros((h,w),bool)
    actor=(abs(x-actor_center)<18)&(abs(y-h*.5)<38)
    # La texture appartient au dessin et non au décor ; pose tenue est possible.
    val=np.sin(.47*(x-actor_center)+.11*y)*34
    col=np.array(actor_color or [170,102,91])
    a[actor]=np.clip(col+val[actor,None],0,255)
    return a,actor


def synthetic():
    w,h=256,128;z=Zone(0,0,w,h);a_model=affine(translate(3),w,h);b_model=affine(translate(1.7),w,h)
    out=[]
    for name,centers,colors,flat in [
        ('rigid_background',[None,None,None],None,False),
        ('background_flat',[None,None,None],None,True),
        ('actor_held',[130,130,130],None,False),
        ('actor_other_motion',[123,130,142],None,False),
        ('actor_same_motion',[127,130,133],None,False),
        ('actor_crossing',[25,35,205],None,False),
        ('actor_isoluma',[130,130,130],[[180,60,60],[180,60,60],[60,95.67,60]],False)]:
        frames=[synthetic_frame(w,h,3*(i-1),centers[i],None if colors is None else colors[i],flat) for i in range(3)]
        # Oracle de l'acteur au milieu, plus son couloir continu ; connu seulement ici.
        center=None if centers[1] is None else (centers[1]+centers[2])/2
        _,actor_mid=synthetic_frame(w,h,1.5,center)
        swept=np.zeros((h,w),bool);Y,X=np.mgrid[:h,:w]
        if center is not None:swept=(X>=min(centers[1],centers[2])-18)&(X<=max(centers[1],centers[2])+18)&(abs(Y-h*.5)<38)
        idx=(z.y-.5).astype(int),(z.x-.5).astype(int);occ=actor_mid[idx];sw=swept[idx]
        for radius in [0,1,2]:
            g,*_=z.ownership(*[box(f[0],radius) for f in frames],a_model,b_model,a_model,b_model)
            after=g*(~sw)
            out.append(dict(name=name,radius=radius,background_before=float(g[~occ].mean()*100),background_after=float(after[~occ].mean()*100),
               false_actor=float(g[occ].mean()*100) if occ.any() else 0.,false_actor_after=float(after[occ].mean()*100) if occ.any() else 0.))
    return out


def annotation95(z):
    m=Image.new('1',(960,540));d=ImageDraw.Draw(m)
    polys=[[(438,86),(493,86),(532,100),(546,130),(544,169),(513,166),(484,145),(462,161),(441,151),(433,121)],
           [(449,174),(492,177),(525,205),(525,240),(512,256),(490,275),(438,280),(437,218)],
           [(495,256),(515,256),(515,335),(498,403),(482,435),(464,432),(474,403),(490,349)],
           [(438,288),(484,278),(483,335),(465,395),(413,393),(425,353)],
           [(420,415),(465,435),(479,455),(481,530),(403,530),(407,470)]]
    for p in polys:d.polygon(p,fill=1)
    return np.array(m)[(z.y-.5).astype(int),(z.x-.5).astype(int)]


def real():
    # RGB 960×540 aligné Y bit-identique : cette preuve est indépendante des checks Y8/LK.
    rgb=np.memmap('/tmp/nia-decor/masque-fin/nia.rgb',np.uint8,mode='r',shape=(145,540,960,3))
    rows=np.genfromtxt(ROOT/'nia7-local-gap'/'ref.tsv',names=True,delimiter='\t')
    z=Zone(32,64,736,536);x,y=z.x,z.y
    rois={'fence':(x>=40)&(x<360)&(y>=425)&(y<500),'left':(x>=320)&(x<415)&(y>=400)&(y<510),
          'right':(x>=640)&(x<720)&(y>=400)&(y<510),'actor95':annotation95(z)}
    out=[]
    model=lambda i,p:affine([rows[i][f'{p}{k}'] for k in range(6)],960,540)
    for radius in [0,1,2]:
        prev,a=box(np.asarray(rgb[13],dtype=float),radius),box(np.asarray(rgb[14],dtype=float),radius)
        for pair in range(14,120):
            b=box(np.asarray(rgb[pair+1],dtype=float),radius)
            gain,oa,ob,stable,unique=z.ownership(prev,a,b,model(pair,'a'),model(pair,'b'),model(pair-1,'a'),model(pair-1,'b'))
            base=np.fromfile(Path('/tmp/nia-decor/masque-fin/baseline/masks')/f'{pair:03}.mask',np.uint8).reshape(5,34,60)[2]
            hybrid=np.fromfile(Path('/tmp/nia-decor/masque-fin/hybride8/masks')/f'{pair:03}.mask',np.uint8).reshape(5,68,120)[2]
            local=np.fromfile(ROOT/'nia7-local-gap'/'masks'/f'{pair:03}.mask',np.uint8).reshape(2,34,60)[0]
            weights={'baseline':gate(base,x,y,16),'hybrid':gate(hybrid,x,y,8),'local':gate(local,x,y,16)}
            weights['added']=np.maximum(weights['hybrid']-weights['baseline'],0)
            for label,roi in rois.items():
                if label=='actor95' and pair!=95:continue
                for name,wgt in weights.items():
                    out.append(dict(radius=radius,pair=pair,roi=label,mask=name,before=float(wgt[roi].mean()*100),after=float((wgt*gain)[roi].mean()*100),
                       ownership_alone=float(gain[roi].mean()*100)))
            prev,a=a,b
    return out


if __name__=='__main__':
    s=synthetic();r=real()
    summary={}
    for radius in [0,1,2]:
        for roi in ['fence','left','right','actor95']:
            for name in ['baseline','hybrid','local','added']:
                a=[v for v in r if (v['radius'],v['roi'],v['mask'])==(radius,roi,name)]
                k=f'{radius}_{roi}_{name}';summary[k]={f:float(np.median([p[f] for p in a])) for f in ['before','after','ownership_alone']}
    (ROOT/('propriete-relative.json' if RELATIVE else 'propriete.json')).write_text(json.dumps({'synthetic':s,'summary':summary,'real':r},indent=2)+'\n')
    for v in s:print(v,flush=True)
    for k,v in summary.items():print(k,v,flush=True)
