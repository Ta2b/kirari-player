"""Porte régionale exploratoire fixée AVANT le rejeu f70–83.

Cette preuve source est complémentaire au comparatif oracle RIFE et à la
propriété/occupation/sweep ; elle ne remplace pas une garde pixel Y4/12.
Seuil spectral choisi sur témoins synthétiques antérieurs (12.3% positif,
26–51% négatifs) ; les contrefaits repliés sont testés séparément.
"""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('validation',HERE/'validation-coherente.py');v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
rec=v.rec;analytic=v.analytic;ROOT=v.ROOT

MAX_NYQUIST=15.0  # énergie radiale >.35 cycles/pixel SOURCE, %
MIN_CORR=.95
MAX_MEAN_LOWPASS=4.0
MAX_P95_LOWPASS=12.0
MAX_PHASE_GAP=.5
MIN_DISTINCT_PHASES=4
PHASE_SEPARATION=.05


def phases_summary(phases):
    z=np.sort(np.mod(np.asarray(phases,dtype=float),1));z=np.where(z>1-1e-8,0,z);z=np.sort(z)
    gaps=np.diff(np.r_[z,z[0]+1]);idx=int(np.argmax(gaps));ordered=np.r_[z[idx+1:],z[:idx+1]+1]
    distinct=0;last=-10.
    for p in ordered:
        if p-last>=PHASE_SEPARATION-1e-8:distinct+=1;last=p
    return {'phases':z.tolist(),'max_gap':float(gaps.max()),'distinct':distinct}


def evaluate(images,models,roi):
    x0,y0,x1,y1=roi;y,x=np.mgrid[y0:y1,x0:x1];P=np.stack([x.ravel()+.5,y.ravel()+.5]);center=np.array([(x0+x1)/2,(y0+y1)/2])
    anchor=images[0];cumulative=(np.eye(2),np.zeros(2));motion=[];records=[]
    for i,img in enumerate(images):
        if i:cumulative=v.compose(models[i-1],cumulative)
        cur=cumulative[0]@center+cumulative[1]-center;motion.append(cur)
        truth=img[y,x];q=v.coords(v.inv(cumulative),P,x.shape)
        pred=rec.sample(anchor,q);m=v.metrics(pred,truth)
        low=v.metrics(analytic.box(pred,3),analytic.box(truth,3))
        records.append(dict(frame=i,nyquist=v.bandwidth(truth),corr=m['corr_Y'],low_mean=low['mean_RGB'],low_p95=low['p95_RGB']))
    # Axe dominant de déplacement, défini par données géométriques et non par texture.
    motion=np.asarray(motion);axis=0 if np.ptp(motion[:,0])>=np.ptp(motion[:,1]) else 1
    ph=phases_summary(motion[:,axis]);pass_spectral=max(r['nyquist'] for r in records)<=MAX_NYQUIST
    pass_phase=ph['distinct']>=MIN_DISTINCT_PHASES and ph['max_gap']<=MAX_PHASE_GAP
    pass_closure=all(r['corr']>=MIN_CORR and r['low_mean']<=MAX_MEAN_LOWPASS and r['low_p95']<=MAX_P95_LOWPASS for r in records)
    # Ne pas extrapoler un warp vers le bord hors du support du vrai plan.
    return {'pass':bool(pass_spectral and pass_phase and pass_closure),'pass_spectral':bool(pass_spectral),'pass_phase':bool(pass_phase),
        'pass_closure':bool(pass_closure),'nyquist_max':max(r['nyquist'] for r in records),'corr_min':min(r['corr'] for r in records),
        'low_mean_max':max(r['low_mean'] for r in records),'low_p95_max':max(r['low_p95'] for r in records),'phase':ph,'axis':axis,'frames':records}


def evaluate_atlas(images,models,roi):
    """Ancre FIXE des trois premières sources, jamais réestimée avec celles de validation."""
    x0,y0,x1,y1=roi;y,x=np.mgrid[y0:y1,x0:x1];P=np.stack([x.ravel()+.5,y.ravel()+.5]);center=np.array([(x0+x1)/2,(y0+y1)/2])
    transforms=[(np.eye(2),np.zeros(2))]
    for m in models:transforms.append(v.compose(m,transforms[-1]))
    corners=np.array([[x0+.5,x1-.5,x0+.5,x1-.5],[y0+.5,y0+.5,y1-.5,y1-.5]])
    back=[v.inv(m)[0]@corners+v.inv(m)[1][:,None] for m in transforms]
    all_back=np.concatenate(back,axis=1);h,w=images[0].shape[:2]
    visible=bool(np.all((all_back[0]>=.5)&(all_back[0]<=w-.5)&(all_back[1]>=.5)&(all_back[1]<=h-.5)))
    ax0=max(0,int(np.floor(all_back[0].min()))-4);ax1=min(w,int(np.ceil(all_back[0].max()))+4)
    ay0=max(0,int(np.floor(all_back[1].min()))-4);ay1=min(h,int(np.ceil(all_back[1].max()))+4)
    yy,xx=np.mgrid[ay0:ay1,ax0:ax1];A=np.stack([xx.ravel()+.5,yy.ravel()+.5]);initial=[]
    for i in range(3):initial.append(rec.sample(images[i],v.coords(transforms[i],A,xx.shape)))
    fixed=np.mean(initial,axis=0);records=[];motion=[]
    for i,img in enumerate(images):
        cumulative=transforms[i];cur=cumulative[0]@center+cumulative[1]-center;motion.append(cur)
        truth=img[y,x];nyquist=v.bandwidth(truth)
        recs={'frame':i,'nyquist':nyquist}
        if i>=3:
            q=v.coords(v.inv(cumulative),P,x.shape,(ax0,ay0));pred=rec.sample(fixed,q)
            m=v.metrics(pred,truth);low=v.metrics(analytic.box(pred,3),analytic.box(truth,3))
            contrast=float(np.std(pred@v.BT709)/max(np.std(truth@v.BT709),1e-6))
            recs.update(corr=m['corr_Y'],low_mean=low['mean_RGB'],low_p95=low['p95_RGB'],contrast=contrast)
        records.append(recs)
    motion=np.asarray(motion);axis=0 if np.ptp(motion[:,0])>=np.ptp(motion[:,1]) else 1
    ph=phases_summary(motion[:,axis]);validation=records[3:];pass_spectral=max(r['nyquist'] for r in records)<=MAX_NYQUIST
    pass_phase=ph['distinct']>=MIN_DISTINCT_PHASES and ph['max_gap']<=MAX_PHASE_GAP
    pass_closure=visible and bool(validation) and all(r['corr']>=MIN_CORR and r['low_mean']<=MAX_MEAN_LOWPASS and r['low_p95']<=MAX_P95_LOWPASS and .90<=r['contrast']<=1.10 for r in validation)
    return {'pass':bool(pass_spectral and pass_phase and pass_closure),'pass_spectral':bool(pass_spectral),'pass_phase':bool(pass_phase),'pass_closure':bool(pass_closure),
            'nyquist_max':max(r['nyquist'] for r in records),'corr_min':min(r['corr'] for r in validation),'low_mean_max':max(r['low_mean'] for r in validation),
            'low_p95_max':max(r['low_p95'] for r in validation),'contrast_min':min(r['contrast'] for r in validation),'contrast_max':max(r['contrast'] for r in validation),
            'phase':ph,'visible_anchor':visible,'frames':records}


def sinus(w,h,dx,frequency,point=True,phase=.17,color_shift=0):
    y,x=np.mgrid[:h,:w];x=x.astype(float)-dx
    # Une fréquence >Nyquist se replie dans les basses dans l'image point-samplée.
    amplitude=1. if point else np.sinc(frequency)
    s=.5+.32*amplitude*np.sin(2*np.pi*(frequency*x+.03*y+phase))+.12*np.sin(2*np.pi*(.06*x-.08*y))
    return np.clip(np.stack([32+175*s+color_shift,26+150*s-color_shift*.2126/.7152,18+130*s],axis=-1),0,255)


def synthetics(atlas=False):
    w,h=384,128;roi=(100,20,300,108);out=[]
    for name,profile,n,dx in [('bandlimited','sinus',1,5.9026),('gaussian_aa','gaussian',8,5.9026),('narrow_aa','narrow',8,5.9026),
         ('step_aa','step',8,5.9026),('narrow_point','narrow',1,5.9026),('step_point_integer','step',1,6.),
         ('folded_alias','folded',1,5.9026),('folded_alias_integer','folded',1,6.),('isoluma_change','isoluma',1,5.9026)]:
        models=[(np.eye(2),np.array([dx,0.])) for _ in range(8)];images=[]
        for i in range(9):
            if profile in ('sinus','folded','isoluma'):
                f=.13 if profile!='folded' else .82;color_shift=35 if profile=='isoluma' and i>=4 else 0
                images.append(sinus(w,h,i*dx,f,True,.17,color_shift))
            else:images.append(analytic.render(w,h,i*dx,.17,n,profile))
        result=(evaluate_atlas if atlas else evaluate)(images,models,roi);result.update(name=name,dx=dx);out.append(result)
    return out


def actual(first=70,atlas=False,roi=(90,855,315,1005)):
    # Nouvelle portion non utilisée par le choix précédent (f31–43).
    native=np.memmap('/tmp/nia-decor/masque-fin/nia1920.rgb',np.uint8,mode='r',shape=(145,1080,1920,3))
    data=np.genfromtxt('/tmp/nia-decor/masque-fin/baseline/ref.tsv',names=True,delimiter='\t')
    images=[native[i].astype(np.float32) for i in range(first,first+14)];models=[v.affine([data[i][f'm{k}'] for k in range(6)],scale=2) for i in range(first,first+13)]
    return (evaluate_atlas if atlas else evaluate)(images,models,roi)


def sweep():
    native=np.memmap('/tmp/nia-decor/masque-fin/nia1920.rgb',np.uint8,mode='r',shape=(145,1080,1920,3))
    data=np.genfromtxt('/tmp/nia-decor/masque-fin/baseline/ref.tsv',names=True,delimiter='\t')
    windows=[14,28,42,56,70,84,98,106]
    # Fenêtres géométriques fixées a priori pour l'audit d'extension spatiale : bord entrant, intérieur gauche,
    # gauche rapprochée du dessin, droite. La preuve n'est jamais découpée au pixel selon son score.
    regions={'gauche_loin':(90,855,315,1005),'gauche_milieu':(320,855,640,1005),
             'gauche_actrice':(640,855,800,1005),'droite':(1280,855,1440,1005),'bord_entrant':(0,855,220,1005)}
    out=[]
    for first in windows:
        images=[native[i].astype(np.float32) for i in range(first,first+14)]
        models=[v.affine([data[i][f'm{k}'] for k in range(6)],scale=2) for i in range(first,first+13)]
        for label,roi in regions.items():
            r=evaluate_atlas(images,models,roi);out.append({'first':first,'region':label,**r})
            print(first,label,'pass',r['pass'],'mean',round(r['low_mean_max'],3),'p95',round(r['low_p95_max'],3),'corr',round(r['corr_min'],4),'visible',r['visible_anchor'],flush=True)
    return out


def largest_rectangle(bits):
    best=(0,0,0,0);area=0;h,w=bits.shape
    for y0 in range(h):
        cols=np.ones(w,bool)
        for y1 in range(y0,h):
            cols&=bits[y1];begin=None
            for x in range(w+1):
                if x<w and cols[x]:
                    if begin is None:begin=x
                elif begin is not None:
                    size=(x-begin)*(y1-y0+1)
                    if size>area:best=(begin,y0,x,y1+1);area=size
                    begin=None
    return best,area


def lueur():
    q=Path('/tmp/nia-decor/qualification-etendue');r=Path('/tmp/nia-decor/deux-locaux/corpus/lueur')
    data=np.genfromtxt(r/'ref.tsv',names=True,delimiter='\t');baseline=np.genfromtxt(q/'apres-overlap/lueur/ref.tsv',names=True,delimiter='\t')
    rgb=np.memmap(q/'lueur/rgb24.raw',np.uint8,mode='r',shape=(160,540,960,3));out={}
    for plane in ('a','b'):
        block=0 if plane=='a' else 1
        common=np.logical_and.reduce([np.fromfile(r/'masks'/f'{i:03}.mask',np.uint8).reshape(2,34,60)[block]>0 for i in range(98,106)])
        rect,area=largest_rectangle(common);x0,y0,x1,y1=rect;roi=(16*x0,16*y0,min(960,16*x1),min(540,16*y1))
        if area<48 or roi[2]-roi[0]<96 or roi[3]-roi[1]<96:
            out[plane]={'roi':roi,'area_tiles':area,'pass':False,'reason':'support spatial trop petit'};continue
        images=[rgb[i].astype(float) for i in range(98,107)];models=[v.affine([data[i][f'{plane}{k}'] for k in range(6)],scale=1) for i in range(98,106)]
        out[plane]={'roi':roi,'area_tiles':area,**evaluate_atlas(images,models,roi)}
    out['route']={'primary_accepted':int(np.sum(baseline['primary_skip'][98:122]==0)),'pairs':24,'two_local_selected':0}
    return out


if __name__=='__main__':
    if '--sweep' in sys.argv:
        r=sweep();(ROOT/'porte-region-sweep.json').write_text(json.dumps(r,indent=2)+'\n');raise SystemExit
    elif '--lueur' in sys.argv:
        r=lueur();(ROOT/'porte-lueur.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2));raise SystemExit
    elif '--atlas' in sys.argv:
        syn=synthetics(atlas=True);a=actual(90,True);raw=actual(90,False)
        (ROOT/'porte-region-atlas.json').write_text(json.dumps({'synthetic':syn,'actual_atlas':a,'actual_raw':raw},indent=2)+'\n')
        rows=syn+[dict(name='Nia nouvelle portion atlas',**a),dict(name='Nia nouvelle portion brute',**raw)]
    else:
        syn=synthetics();a=actual();(ROOT/'porte-region.json').write_text(json.dumps({'synthetic':syn,'actual':a},indent=2)+'\n')
        rows=syn+[dict(name='Nia nouvelle portion',**a)]
    for s in rows:
        print(s['name'],'pass',s['pass'],'spectral',s['pass_spectral'],'phase',s['pass_phase'],'closure',s['pass_closure'],
              'nyquist',round(s['nyquist_max'],3),'corr min',round(s['corr_min'],4),'low mean',round(s['low_mean_max'],3),'p95',round(s['low_p95_max'],3),
              'phase gap',round(s['phase']['max_gap'],3),'distinct',s['phase']['distinct'],flush=True)
