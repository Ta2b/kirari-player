"""Raccord cohérent G/RIFE : aucun mélange sur une frontière de phase incompatible.

Prototype CPU conservateur, sans segmentation apprise ni activation lecteur.
Deux blocs dont la frontière ne peut pas être fondue sont solidaires. Une
composante solidaire ne passe à G que si TOUT son support est certifié.
Les frontières physiques explicites sont des oracles dans les synthèses,
jamais supposées à partir d'une simple absence de preuve dans le vrai clip.
"""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
import numpy as np
from PIL import Image,ImageDraw

HERE=Path(__file__).parent
def load(name,file):
    s=importlib.util.spec_from_file_location(name,HERE/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

phase=load('phase','phase-grillage.py');rec=phase.rec
proof=load('porte','porte-region-spectrale.py');prop=load('propriete','preuve-propriete.py');comp=load('composantes','composantes-plan.py')
ROOT=rec.ROOT


class Union:
    def __init__(self,n):self.p=list(range(n));self.size=[1]*n
    def find(self,i):
        while self.p[i]!=i:self.p[i]=self.p[self.p[i]];i=self.p[i]
        return i
    def join(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return
        if self.size[a]<self.size[b]:a,b=b,a
        self.p[b]=a;self.size[a]+=self.size[b]


def flat_transport(g,r,source_delta,geometry):
    """Bande peu texturée confirmée par deux sources sous la bonne affine, hors balayage."""
    def gradients(a):
        h,w=a.shape[:2];gx=np.max(abs(np.diff(a,axis=1)),axis=-1);gy=np.max(abs(np.diff(a,axis=0)),axis=-1)
        p=np.zeros((h,w));p[:,:-1]=np.maximum(p[:,:-1],gx);p[:,1:]=np.maximum(p[:,1:],gx)
        p[:-1]=np.maximum(p[:-1],gy);p[1:]=np.maximum(p[1:],gy);return p
    return (gradients(g)<=3)&(gradients(r)<=3)&(source_delta<=12)&geometry


def partition(g,r,allowed,block=8,strip=2,minimum=8,physical_x=None,physical_y=None,qualify=None,flat=None):
    """G autorisé seulement dans des blocs entièrement certifiés, coupures naturelles ou RGB<=12."""
    h,w=allowed.shape;assert h%block==w%block==0
    rows,cols=h//block,w//block;d=np.max(abs(g-r),axis=-1)
    safe_x=np.zeros((rows,cols-1),bool);safe_y=np.zeros((rows-1,cols),bool)
    physical_x=np.zeros_like(safe_x) if physical_x is None else physical_x
    physical_y=np.zeros_like(safe_y) if physical_y is None else physical_y
    u=Union(rows*cols);id=lambda y,x:y*cols+x
    for iy in range(rows):
        for ix in range(cols-1):
            x=(ix+1)*block;ys=slice(max(0,iy*block-1),min(h,(iy+1)*block+1))
            # Un pixel de halo au-delà du dernier alpha fractionnaire (gradient discret), aussi aux coins.
            ss=(ys,slice(x-strip-1,x+strip+1));max_d=float(d[ss].max())
            safe_x[iy,ix]=max_d<=12 or (flat is not None and bool(flat[ss].all()) and max_d<=12*strip)
            if not safe_x[iy,ix] and not physical_x[iy,ix]:u.join(id(iy,ix),id(iy,ix+1))
    for iy in range(rows-1):
        for ix in range(cols):
            y=(iy+1)*block;xs=slice(max(0,ix*block-1),min(w,(ix+1)*block+1))
            ss=(slice(y-strip-1,y+strip+1),xs);max_d=float(d[ss].max())
            safe_y[iy,ix]=max_d<=12 or (flat is not None and bool(flat[ss].all()) and max_d<=12*strip)
            if not safe_y[iy,ix] and not physical_y[iy,ix]:u.join(id(iy,ix),id(iy+1,ix))
    grid=allowed.reshape(rows,block,cols,block).all(axis=(1,3));groups={}
    for iy in range(rows):
        for ix in range(cols):groups.setdefault(u.find(id(iy,ix)),[]).append((iy,ix))
    active=np.zeros_like(grid);components=[]
    for cells in groups.values():
        certified=all(grid[y,x] for y,x in cells);candidate=certified and len(cells)>=minimum
        box=(min(x for y,x in cells)*block,min(y for y,x in cells)*block,(max(x for y,x in cells)+1)*block,(max(y for y,x in cells)+1)*block)
        evidence=None
        if candidate and qualify is not None:evidence=qualify(box);candidate=bool(evidence['pass'])
        if candidate:
            for y,x in cells:active[y,x]=True
        components.append(dict(blocks=len(cells),box=box,certified=certified,selected=candidate,evidence=evidence))
    alpha=np.repeat(np.repeat(active,block,axis=0),block,axis=1).astype(float)
    # Feather UNIQUEMENT dans la bande RGB-alignée, côté G : n'ajoute jamais de poids hors permission.
    for iy in range(rows):
        for ix in range(cols-1):
            if active[iy,ix]==active[iy,ix+1]:continue
            assert safe_x[iy,ix] or physical_x[iy,ix]
            if not safe_x[iy,ix]:continue
            x=(ix+1)*block;ys=slice(iy*block,(iy+1)*block)
            for n in range(strip):
                xx=x-1-n if active[iy,ix] else x+n
                alpha[ys,xx]=np.minimum(alpha[ys,xx],(n+.5)/strip)
    for iy in range(rows-1):
        for ix in range(cols):
            if active[iy,ix]==active[iy+1,ix]:continue
            assert safe_y[iy,ix] or physical_y[iy,ix]
            if not safe_y[iy,ix]:continue
            y=(iy+1)*block;xs=slice(ix*block,(ix+1)*block)
            for n in range(strip):
                yy=y-1-n if active[iy,ix] else y+n
                alpha[yy,xs]=np.minimum(alpha[yy,xs],(n+.5)/strip)
    assert not np.any((alpha>0)&~allowed)
    if not physical_x.any() and not physical_y.any():
        assert seam(alpha,g,r)['high_edges']==0,'feather hors bande RGB-alignée'
    return alpha,components,active


def seam(alpha,g,r):
    d=np.max(abs(g-r),axis=-1)
    ax=abs(np.diff(alpha,axis=1));ay=abs(np.diff(alpha,axis=0))
    ex=ax*np.maximum(d[:,:-1],d[:,1:]);ey=ay*np.maximum(d[:-1],d[1:]);e=np.r_[ex.ravel(),ey.ravel()]
    used=np.r_[ax.ravel(),ay.ravel()]>1e-8
    return {'length':int(used.sum()),'injection_total':float(e.sum()),'p95_on_seam':float(np.percentile(e[used],95)) if used.any() else 0.,
            'max_on_seam':float(e.max()),'high_edges':int((e>12).sum())}


def synth_frame(t=0.,post=True,actor=False,permission_actor=True):
    w,h=320,160;y,x=np.mgrid[:h,:w];shift=t*2.7
    def lattice(dx):
        z=.5+.24*np.sin(.77*(x-shift-dx)+.65*y)+.24*np.sin(.79*(x-shift-dx)-.54*y)
        return np.clip(np.stack([30+180*z,20+145*z,15+120*z],axis=-1),0,255)
    g=lattice(0);r=lattice(4.5)
    # Le montant appartient au plan ; G et RIFE le voient à la même phase. Il constitue une vraie bande de raccord.
    if post:
        p=abs(x-(160+shift))<16;g[p]=[144,121,83];r[p]=[144,121,83]
    allowed=x<160+shift
    occ=np.zeros((h,w),bool)
    if actor:
        # Le balayage protège plus que la silhouette à l'instant ; invariant du planificateur.
        occ=(abs(x-(80+shift))<35)&(abs(y-80)<44)
        g[occ]=[166,70,51];r[occ]=[166,70,51]
        if permission_actor:allowed&=~((abs(x-(80+shift))<48)&(abs(y-80)<48))
    return g,r,allowed,occ


def synthetics():
    out=[]
    for name,post,actor in [('continuous',False,False),('post',True,False),('post_actor_sweep',True,True)]:
        previous=None
        for t in range(5):
            g,r,allow,occ=synth_frame(t,post,actor)
            alpha,components,_=partition(g,r,allow)
            tex=r+alpha[:,:,None]*(g-r);err=np.max(abs(tex-g),axis=-1)
            y,x=np.mgrid[:alpha.shape[0],:alpha.shape[1]]
            old=rec.bilinear(previous,x-2.7,y) if previous is not None else alpha
            flip=float(np.mean(abs(old-alpha)))
            out.append(dict(name=name,frame=t,coverage=float(alpha.mean()),flip=flip,actor_weight=float(alpha[occ].sum()) if occ.any() else 0.,
                  allowed_quality_mean=float(err[allow].mean()),seam=seam(alpha,g,r),selected=sum(c['selected'] for c in components)))
            previous=alpha
    return out


def camera_mask(pair,x,y):
    raw=np.fromfile(Path('/tmp/nia-decor/deux-locaux/nia7-local-gap/masks')/f'{pair:03}.mask',np.uint8).reshape(2,34,60)[0]>0
    clean=np.zeros_like(raw)
    for c in comp.components(raw):
        if len(c)>=16:
            for row,col in c:clean[row,col]=True
    return prop.gate(clean,(x+.5)/(8/3),(y+.5)/(8/3),16)


def actual():
    caps=rec.CAPS;sources=phase.SOURCES
    # Capture actuelle : fenêtre supérieure hors sous-titres. Si des captures propres sont fournies,
    # analyser toute la hauteur de la grille et le voisin de la silhouette.
    clean_dir=Path(sys.argv[sys.argv.index('--clean')+1]) if '--clean' in sys.argv else None
    if clean_dir:
        caps=clean_dir;sources=clean_dir/'sources';region=(0,1024,1120,1440)
        a_name,b_name='off-001.ppm','off-002.ppm'
    else:region=(0,1040,1120,1184);a_name,b_name='off-001.ppm','off-002.ppm'
    x0,y0,x1,y1=region;y,x=np.mgrid[y0:y1,x0:x1]
    off=np.array(Image.open(caps/'off-003.ppm'),float)[y0:y1,x0:x1]
    a,b=[np.array(Image.open(sources/name),float) for name in (a_name,b_name)]
    data=np.genfromtxt('/tmp/nia-decor/masque-fin/baseline/ref.tsv',names=True,delimiter='\t');model=[data[37][f'm{k}'] for k in range(6)];t=5/7
    qa,qb=phase.map_display(x,y,model,t);wa,wb=rec.sample(a,qa),rec.sample(b,qb);g=(1-t)*wa+t*wb
    mask=camera_mask(37,x,y);permission=mask>=.999
    pair_gate=np.clip(1-(abs((wa-wb)@rec.BT709)-4)/8,0,1)*mask
    # Optimiste : seulement le support A, pas encore la preuve atlas. Si même ce majorant ne trouve
    # aucun raccord, ne pas sauver un rectangle arbitraire. La seconde route vérifie chaque composante.
    base,comps,_=partition(g,off,permission,block=8,strip=2,minimum=64)
    native=np.memmap('/tmp/nia-decor/masque-fin/nia1920.rgb',np.uint8,mode='r',shape=(145,1080,1920,3))
    images=[native[i].astype(np.float32) for i in range(24,38)]
    ms=[proof.v.affine([data[i][f'm{k}'] for k in range(6)],scale=2) for i in range(24,37)]
    def qualify(box):
        # Le rectangle est le bbox dérivé de la composante, pas choisi après lecture des scores.
        rx0,ry0,rx1,ry1=box;roi=(int((rx0+x0)*.75),int((ry0+y0)*.75),int((rx1+x0)*.75),int((ry1+y0)*.75))
        if roi[2]-roi[0]<96 or roi[3]-roi[1]<96 or (roi[2]-roi[0])*(roi[3]-roi[1])<128*96:
            return {'pass':False,'reason':'support spectral trop petit','roi':roi}
        r=proof.evaluate_atlas(images,ms,roi);return {'roi':roi,**{k:v for k,v in r.items() if k!='frames'}}
    alpha,qualified,_=partition(g,off,permission,block=8,strip=2,minimum=64,qualify=qualify)
    routes={'OFF':np.zeros_like(alpha),'pixel':pair_gate,'optimiste':base,'region':alpha}
    variants={};flat=flat_transport(g,off,np.max(abs(wa-wb),axis=-1),mask>0)
    for name,bs,ss,ft in [('strict4',4,2,None),('strict2',2,1,None),('flat8',8,2,flat),('flat4',4,2,flat)]:
        minimum=64*(8//bs)**2
        optimistic,cf,_=partition(g,off,permission,block=bs,strip=ss,minimum=minimum,flat=ft)
        candidate,cq,_=partition(g,off,permission,block=bs,strip=ss,minimum=minimum,qualify=qualify,flat=ft)
        variants[name]={'coverage_optimistic':float(optimistic.mean()),'coverage_qualified':float(candidate.mean()),
                        'large_components':[c for c in cf if c['blocks']>=minimum],
                        'qualified':[c for c in cq if c['blocks']>=minimum],'seam':seam(candidate,g,off)}
    stats={};frames={}
    for name,m in routes.items():
        out=np.clip(off+m[:,:,None]*(g-off),0,255);frames[name]=out
        stats[name]={'coverage':float(m.mean()),'seam':seam(m,g,off),'period':rec.texture_stats(out)}
    result={'region_display':region,'routes':stats,'components_optimistic':[c for c in comps if c['blocks']>=64],
            'components_qualified':[c for c in qualified if c['blocks']>=64],'flat_fraction':float(flat.mean()),'variants':variants}
    (ROOT/'raccord-region.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    h,w=off.shape[:2];preview=Image.new('RGB',(w,4*(h+20)));draw=ImageDraw.Draw(preview)
    for i,name in enumerate(routes):preview.paste(Image.fromarray(frames[name].astype(np.uint8)),(0,i*(h+20)+20));draw.text((4,i*(h+20)+3),name,fill='white')
    preview.save(ROOT/'raccord-preview.png')


class Checks(unittest.TestCase):
    def test_continuous_refused(self):
        g,r,p,_=synth_frame(0,False);a,*_=partition(g,r,p);self.assertFalse(a.any())
    def test_physical_post(self):
        g,r,p,_=synth_frame(0,True);a,*_=partition(g,r,p);self.assertGreater(a[:,:120].mean(),.99);self.assertFalse(a[:,200:].any())
        self.assertLessEqual(seam(a,g,r)['max_on_seam'],12)
    def test_actor_sweep(self):
        g,r,p,occ=synth_frame(0,True,True);a,*_=partition(g,r,p);self.assertEqual(a[occ].sum(),0.)
    def test_physical_oracle_hard_cut(self):
        h,w=32,64;g=np.zeros((h,w,3));r=np.full_like(g,100.);p=np.zeros((h,w),bool);p[:,:32]=True
        px=np.zeros((4,7),bool);px[:,3]=True;a,*_=partition(g,r,p,physical_x=px,minimum=1)
        self.assertTrue(np.all(a[:,:32]==1));self.assertFalse(a[:,32:].any())
    def test_refused_proof_cannot_be_feathered(self):
        g,r,p,_=synth_frame(0,True);a,*_=partition(g,r,p,qualify=lambda _: {'pass':False});self.assertFalse(a.any())
    def test_flat_confirmed_post(self):
        g,r,p,_=synth_frame(0,True);y,x=np.mgrid[:g.shape[0],:g.shape[1]];post=abs(x-160)<16;r[post]+=16
        flat=flat_transport(g,r,np.zeros(p.shape),np.ones(p.shape,bool));a,*_=partition(g,r,p,flat=flat)
        self.assertGreater(a[:,:120].mean(),.99);self.assertLessEqual(seam(a,g,r)['max_on_seam'],12)
        # Sans confirmation de propriété, pas de droit supplémentaire de raccorder le post.
        flat=flat_transport(g,r,np.zeros(p.shape),np.zeros(p.shape,bool));b,*_=partition(g,r,p,flat=flat);self.assertFalse(b.any())


if __name__=='__main__':
    if '--test' in sys.argv:unittest.main(argv=[sys.argv[0]])
    elif '--synthetic' in sys.argv:
        s=synthetics();(ROOT/'raccord-synthetiques.json').write_text(json.dumps(s,indent=2)+'\n')
        for q in s:print(q,flush=True)
    else:actual()
