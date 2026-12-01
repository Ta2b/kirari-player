"""Oracle offline de propriété/visibilité et de géométrie NVOF, sans code lecteur.

Les affines causales sont calculées des deux sources et d'un seed antérieur à
A. Le RGB caché ne sert qu'aux mesures. Les labels oracle du milieu peuvent
borner la composition, jamais la prédiction de mouvement. Coordinates centre
continues, en pixels du travail pour le fit, de la sortie pour la synthèse.
"""
import argparse
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'tools/bench/qualite/scene_secondary_spike'))
from guard import bilinear,cubic

IDENTITY=(np.eye(2),np.zeros(2))
BT709=np.array([.2126,.7152,.0722])
FIT_MAX=.5 # même borne géométrique en pixels de travail que le planificateur
LOW_MEAN,LOW_P95=4.,12. # preuve RGB bas-échelle existante, pas la garde de rendu


def exact_fraction(a,m,b):
    if not a<m<b:raise ValueError('trois PTS strictement ordonnés requis')
    return Fraction(m-a,b-a)


def inverse(m):
    lin=np.linalg.inv(m[0]);return lin,-lin@m[1]


def composed(a,b):return a[0]@b[0],a[0]@b[1]+a[1]


def apply(m,points):return points@m[0].T+m[1]


def split(m,t):
    a_to_mid=(np.eye(2)+float(t)*(m[0]-np.eye(2)),float(t)*m[1]);return a_to_mid,composed(m,inverse(a_to_mid))


def json_affine(m):return np.column_stack(m).tolist() if m is not None else None


def affine(data):
    a=np.asarray(data,float)
    if a.shape!=(2,3) or not np.isfinite(a).all() or abs(np.linalg.det(a[:,:2]))<1e-8:raise ValueError('affine non inversible')
    return a[:,:2],a[:,2]


def to_render(m,origin,scale):
    origin=np.asarray(origin,float)
    return m[0],scale*(m[0]@origin+m[1]-origin)


def integral(mask):return np.pad(mask.astype(np.int32),((1,0),(1,0))).cumsum(0).cumsum(1)


def owned_box(ii,x0,y0,x1,y1):
    """Boîte inclusive raster entièrement propriété positive, jamais padding clampé."""
    h,w=ii.shape[0]-1,ii.shape[1]-1
    valid=(x0>=0)&(y0>=0)&(x1<w)&(y1<h)
    a=np.clip(x0,0,w);b=np.clip(x1+1,0,w);c=np.clip(y0,0,h);d=np.clip(y1+1,0,h)
    count=ii[d,b]-ii[c,b]-ii[d,a]+ii[c,a]
    return valid&(count==(x1-x0+1)*(y1-y0+1))


def footprint(labels,plane,q):
    """Les 16 taps Catmull-Rom doivent appartenir à cette matière (conservateur)."""
    x,y=np.floor(q[...,0]-.5).astype(int),np.floor(q[...,1]-.5).astype(int)
    return owned_box(integral(labels==plane),x-1,y-1,x+2,y+2)


def samples(rgb,x,y,method=bilinear):return np.stack([method(rgb[:,:,k],x,y) for k in range(3)],axis=-1)


def patches(rgb,points,radius):
    dy,dx=np.mgrid[-radius:radius+1,-radius:radius+1];x=points[:,0,None]+dx.ravel()-.5;y=points[:,1,None]+dy.ravel()-.5
    return samples(rgb,x,y)


def track(ref,target,labels_ref,labels_target,plane,seed,stride=8,radius=2,search=3):
    """Correspondance patch unique dans un voisinage du seed causal, avant fit et holdout.

    Le seed borne la recherche : pas d'affirmation de résolution d'un alias
    situé hors fenêtre. Le retour est ajusté indépendamment ensuite.
    """
    h,w=labels_ref.shape;y,x=np.mgrid[radius+1:h-radius-1:stride,radius+1:w-radius-1:stride]
    safe=owned_box(integral(labels_ref==plane),x-radius,y-radius,x+radius,y+radius)
    train=((np.indices(x.shape).sum(axis=0)%2)==0)[safe]
    p=np.stack([x[safe]+.5,y[safe]+.5],axis=1);r=patches(ref,p,radius)
    texture=np.max(r.std(axis=1),axis=1)>=LOW_MEAN
    p,r,train=p[texture],r[texture],train[texture]
    if not len(p):return p,p,train,np.zeros(0,bool),{'textured':0,'matched':0}
    q0=apply(seed,p);ii=integral(labels_target==plane)
    # Par défaut la recherche historique est carrée ±3. Une expérience de structure peut imposer
    # une recherche anisotrope, couvrant toute la période apparente sur son axe dominant.
    sx,sy=(search,search) if isinstance(search,int) else search
    offsets=np.array([(x,y) for y in range(-sy,sy+1) for x in range(-sx,sx+1)],float)
    def cost(q):
        ix,iy=np.floor(q[:,0]-.5).astype(int),np.floor(q[:,1]-.5).astype(int)
        # Halo d'un pixel supplémentaire : une affine recalculée à l'epsilon machine ne doit pas
        # transformer la visibilité d'un point de validation exactement sur un centre entier.
        visible=owned_box(ii,ix-radius-1,iy-radius-1,ix+radius+2,iy+radius+2)
        e=np.max(abs(r-patches(target,q,radius)),axis=-1).mean(axis=1)
        return np.where(visible,e,np.inf)
    costs=np.stack([cost(q0+d) for d in offsets])
    best=costs.argmin(axis=0);j=np.arange(len(p));best_d=offsets[best];best_e=costs[best,j]
    # Ne compter que la vraie seconde vallée, pas la case adjacente servant au sous-pixel.
    far=np.max(abs(offsets[:,None,:]-best_d[None,:,:]),axis=2)>=2
    second=np.min(np.where(far,costs,np.inf),axis=0)
    center=(abs(best_d[:,0])<sx)&(abs(best_d[:,1])<sy)&np.isfinite(best_e)&np.isfinite(second)
    base=q0+best_d;q=base.copy();value=best_e.copy()
    # La perte RGB absolue n'est pas quadratique près d'un échantillon. Raffiner la vraie
    # vallée par une petite recherche sous-pixel bornée, pas une parabole biaisée par le seed.
    for step in (.5,.25,.125,.0625):
        start=q.copy()
        for dy in (-step,0.,step):
            for dx in (-step,0.,step):
                candidate=start+[dx,dy];inside=np.max(abs(candidate-base),axis=1)<=.75
                e=cost(candidate);better=center&inside&(e<value)
                q[better]=candidate[better];value[better]=e[better]
    good=center&(value<=.5*second)&(second>=LOW_MEAN)
    return p,q,train,good,{'textured':len(p),'matched':int(good.sum())}


def solve_points(p,q):
    if len(p)<12:return None
    center=p.mean(axis=0);scale=max(float(np.ptp(p[:,0])),float(np.ptp(p[:,1])),1.)
    x=np.column_stack(((p-center)/scale,np.ones(len(p))))
    v,_,rank,_=np.linalg.lstsq(x,q,rcond=None)
    if rank!=3:return None
    lin=v[:2].T/scale;off=v[2]-lin@center
    if not np.isfinite(lin).all() or abs(np.linalg.det(lin))<1e-8:return None
    return lin,off


def fit_one(ref,target,labels_ref,labels_target,plane,seed,stride,search=3,radius=2):
    p,q,train,good,counts=track(ref,target,labels_ref,labels_target,plane,seed,stride,radius,search)
    tr=good&train;held=good&~train;counts.update(train=int(tr.sum()),heldout=int(held.sum()),pass_fit=False)
    if tr.sum()<12 or held.sum()<12:return None,counts,p[held]
    m=solve_points(p[tr],q[tr])
    for _ in range(3):
        if m is None:break
        err=np.linalg.norm(apply(m,p)-q,axis=1);inside=tr&(err<=FIT_MAX)
        if inside.sum()<12:m=None;break
        m=solve_points(p[inside],q[inside]);counts['train_inliers']=int(inside.sum())
    if m is None:return None,counts,p[held]
    err=np.linalg.norm(apply(m,p[held])-q[held],axis=1)
    # RGB de patch bas-échelle sous l'affine FINALE, indépendant des points d'ajustement.
    dst=apply(m,p[held]);a=patches(ref,p[held],2).mean(axis=1);b=patches(target,dst,2).mean(axis=1)
    rgb=np.max(abs(a-b),axis=1);ix,iy=np.floor(dst[:,0]-.5).astype(int),np.floor(dst[:,1]-.5).astype(int)
    visible=owned_box(integral(labels_target==plane),ix-2,iy-2,ix+3,iy+3)
    counts.update(p95_residual=float(np.percentile(err,95)),rms_residual=float(np.sqrt(np.mean(err**2))),
                  low_rgb_mean=float(rgb.mean()),low_rgb_p95=float(np.percentile(rgb,95)),heldout_visible=bool(visible.all()))
    counts['pass_fit']=bool(visible.all() and counts['p95_residual']<=FIT_MAX and
                           counts['low_rgb_mean']<=LOW_MEAN and counts['low_rgb_p95']<=LOW_P95)
    return m,counts,p[held]


def fit_endpoints(left,right,labels_left,labels_right,plane,seed=IDENTITY,stride=8,search=3,radius=2):
    """Signature sans RGB ni masque du milieu : ajuster et valider deux sens endpoint-only."""
    a,b,la=fit_one(left,right,labels_left,labels_right,plane,seed,stride,search,radius)
    c,d,lb=fit_one(right,left,labels_right,labels_left,plane,inverse(seed),stride,search,radius)
    closure=None
    if a is not None and c is not None and len(la) and len(lb):
        e=np.linalg.norm(apply(composed(c,a),la)-la,axis=1);f=np.linalg.norm(apply(composed(a,c),lb)-lb,axis=1)
        closure=max(float(np.percentile(e,95)),float(np.percentile(f,95)))
    ok=bool(b['pass_fit'] and d['pass_fit'] and closure is not None and closure<=FIT_MAX)
    return {'matrix':a if ok else None,'forward_candidate':json_affine(a),'backward_candidate':json_affine(c),
            'pass':ok,'forward':b,'backward':d,'closure_p95':closure}


def difference_stats(image,truth,mask):
    if not mask.any():return None
    d=np.max(abs(image[mask]-truth[mask]),axis=1)
    return {'pixels':int(mask.sum()),'mean_RGB':float(d.mean()),'p95_RGB':float(np.percentile(d,95)),
            'p99.9_RGB':float(np.percentile(d,99.9)),'max_RGB':float(d.max())}


def edge_injection(alpha,g,rife,labels,evaluation):
    delta=np.max(abs(g-rife),axis=-1);total=physical=0;boundary=np.zeros(alpha.shape,bool)
    for axis in (0,1):
        a=np.s_[:-1,:] if axis==0 else np.s_[:,:-1];b=np.s_[1:,:] if axis==0 else np.s_[:,1:]
        active=(alpha[a]!=alpha[b])&evaluation[a]&evaluation[b]
        high=active&(np.maximum(delta[a],delta[b])>LOW_P95)
        # Un contour physique doit séparer des labels différents POSITIFS (0=acteur annoté).
        true_edge=(labels[a]>=0)&(labels[b]>=0)&(labels[a]!=labels[b])
        total+=int((high&~true_edge).sum());physical+=int((high&true_edge).sum())
        boundary[a]|=active;boundary[b]|=active
    return total,physical,boundary


def compose_oracle(left,right,rife,truth,labels_left,labels_right,labels_mid,sweep,models,t,permissions=None,evaluation=None):
    """Compositing upper bound : labels MID autorisés pour occupation, son RGB seulement pour métriques."""
    if not left.shape==right.shape==rife.shape==truth.shape or left.ndim!=3 or left.shape[-1]!=3:raise ValueError('RGB de sortie divergents')
    shape=left.shape[:2]
    if any(x.shape!=shape for x in (labels_left,labels_right,labels_mid,sweep)):raise ValueError('labels/sweep de sortie divergents')
    if not np.issubdtype(rife.dtype,np.floating):rife=rife.astype(np.float32)
    evaluation=np.ones(shape,bool) if evaluation is None else evaluation.astype(bool)
    y,x=np.mgrid[:shape[0],:shape[1]];p=np.stack([x+.5,y+.5],axis=-1)
    image=rife.copy();support=np.zeros(shape,bool);planes={};owners=np.full(shape,-1,np.int16)
    seams=physical=0;boundary=np.zeros(shape,bool)
    for k,(a,b) in sorted(models.items()):
        if k<=0:raise ValueError('un acteur/inconnu n’est jamais une affine à rendre')
        possible=(labels_mid==k)&~sweep;eligible=possible&evaluation
        if not possible.any():
            planes[str(k)]={'eligible':0,'mutual_visible':0,'selected':0,'coverage':0.0,
                            'rife_error':None,'candidate_error':None,'on_support_rife_error':None,'on_support_G_error':None}
            continue
        qa,qb=apply(inverse(a),p),apply(b,p)
        visible=possible&footprint(labels_left,k,qa)&footprint(labels_right,k,qb);alpha=visible.copy()
        if permissions is not None:
            if k not in permissions:alpha[:]=False
            else:alpha&=permissions[k]
        if np.any(alpha&support):raise AssertionError('ordre de profondeur inconnu : collision des labels oracle')
        # Pour le diagnostic, ne matérialiser G que là où il est rendu ou touche une couture. Tous
        # les autres pixels ont alpha=0 et aucun voisin G : ils ne participent pas à la mesure d'arête.
        needed=alpha.copy();needed[1:]|=alpha[:-1];needed[:-1]|=alpha[1:];needed[:,1:]|=alpha[:,:-1];needed[:,:-1]|=alpha[:,1:]
        g=rife.copy()
        if needed.any():
            pa,pb=qa[needed],qb[needed]
            wa=samples(left,pa[:,0]-.5,pa[:,1]-.5,cubic);wb=samples(right,pb[:,0]-.5,pb[:,1]-.5,cubic)
            g[needed]=np.clip((1-float(t))*wa+float(t)*wb,0,255)
        image[alpha]=g[alpha];support|=alpha;owners[alpha]=k
        hi,hp,edge=edge_injection(alpha,g,rife,labels_mid,evaluation);seams+=hi;physical+=hp;boundary|=edge
        planes[str(k)]={'eligible':int(eligible.sum()),'mutual_visible':int((visible&evaluation).sum()),'selected':int((alpha&evaluation).sum()),
                         'coverage':float((alpha&evaluation).sum()/max(eligible.sum(),1)),
                         'rife_error':difference_stats(rife,truth,eligible),'candidate_error':difference_stats(image,truth,eligible),
                         'on_support_rife_error':difference_stats(rife,truth,alpha&evaluation),'on_support_G_error':difference_stats(g,truth,alpha&evaluation)}
    protected=sweep|(labels_mid<=0)
    if not np.array_equal(image[protected],rife[protected]):raise AssertionError('l’acteur, un sweep ou un inconnu a été modifié')
    edge=boundary&evaluation;rife_edge=difference_stats(rife,truth,edge);out_edge=difference_stats(image,truth,edge)
    report={'planes':planes,'unproved_high_seams':seams,'physical_high_seams':physical,'seam_pass':seams==0,
            'protected_pixels_changed':int(np.any(image[protected]!=rife[protected],axis=1).sum()),
            'boundary_rife':rife_edge,'boundary_candidate':out_edge,
            'boundary_nondegradation':bool(rife_edge and out_edge and all(out_edge[k]<=rife_edge[k]+1e-9 for k in ('p95_RGB','p99.9_RGB'))),
            'evaluated_support_pixels':int((support&evaluation).sum())}
    return {'image':image,'support':support,'owners':owners,'report':report}


def transported_flip(before,after,previous_to_current,before_domain=None,after_domain=None):
    y,x=np.mgrid[:after.shape[0],:after.shape[1]];q=apply(inverse(previous_to_current),np.stack([x+.5,y+.5],axis=-1))
    sx,sy=np.floor(q[...,0]).astype(int),np.floor(q[...,1]).astype(int)
    valid=(sx>=0)&(sy>=0)&(sx<before.shape[1])&(sy<before.shape[0])
    old=before[np.clip(sy,0,before.shape[0]-1),np.clip(sx,0,before.shape[1]-1)]
    if before_domain is not None:valid&=before_domain[np.clip(sy,0,before.shape[0]-1),np.clip(sx,0,before.shape[1]-1)]
    if after_domain is not None:valid&=after_domain
    union=(old|after)&valid;return float(((old^after)&valid).sum()/max(union.sum(),1))


def path_at(base,path):return Path(path) if Path(path).is_absolute() else base/path


def array_at(spec,base):
    if isinstance(spec,str):return np.load(path_at(base,spec),mmap_mode='r',allow_pickle=False)
    if 'raw' in spec:
        out=np.memmap(path_at(base,spec['raw']),dtype=np.dtype(spec['dtype']),mode='r',shape=tuple(spec['shape']))[spec['index']]
    else:out=np.load(path_at(base,spec['npy']),mmap_mode='r',allow_pickle=False)
    return np.asarray(out,dtype=np.float32)*spec.get('value_scale',1.) if 'value_scale' in spec else out


def label_at(spec,base,shape):
    """Labels oracle natives : -1 inconnu, 0 acteur/occulteur, >0 matière.

    Les polygones d'annotation sont appliqués dans l'ordre, acteur/inconnu
    en dernier. Ce format ne fabrique jamais une annotation à partir de G.
    """
    if spec is None:raise ValueError('annotation oracle manquante')
    if isinstance(spec,str) and spec.endswith('.json'):spec=json.loads(path_at(base,spec).read_text())
    if isinstance(spec,dict) and 'polygons' in spec:
        if not spec['polygons']:raise ValueError('annotation vide : inconnu intégral n’est pas un oracle de succès')
        h,w=shape;image=Image.new('I',(w,h),-1);draw=ImageDraw.Draw(image)
        for p in spec['polygons']:
            if len(p['points'])<3 or not all(len(q)==2 for q in p['points']):raise ValueError('polygone oracle invalide')
            draw.polygon([tuple(q) for q in p['points']],fill=int(p['label']))
        out=np.asarray(image,dtype=np.int16)
    else:out=np.asarray(array_at(spec,base),dtype=np.int16)
    if out.shape!=shape or np.any(out< -1):raise ValueError('forme/labels oracle invalides')
    return out


def render_labels(labels,crop,scale):
    x0,y0,x1,y1=crop;return np.repeat(np.repeat(labels[y0:y1,x0:x1],scale,axis=0),scale,axis=1)


def render_rife(spec,base,a,b,t,scale,left_id,right_id,pts):
    """Témoin RIFE direct à la fraction exacte, même source SPAN que G."""
    if 'npz' not in spec:
        if ((spec.get('t_num'),spec.get('t_den'),spec.get('left_id'),spec.get('right_id'))!=(t.numerator,t.denominator,left_id,right_id)
            or spec.get('pts_us')!=pts):
            raise ValueError('témoin RIFE sans fraction/identités exactes')
        result=np.asarray(array_at(spec,base),dtype=np.float32)
        if result.shape!=a.shape:raise ValueError('forme RIFE de sortie divergente')
        return result
    with np.load(path_at(base,spec['npz']),allow_pickle=False) as flow_file:
        if not {'t_num','t_den','left_id','right_id','pts_us'}<=set(flow_file.files) or (
            int(flow_file['t_num']),int(flow_file['t_den']),int(flow_file['left_id']),int(flow_file['right_id']))!=(t.numerator,t.denominator,left_id,right_id):
            raise ValueError('flux RIFE de la mauvaise fraction (ancien milieu .5 non attesté)')
        if list(flow_file['pts_us'])!=pts:raise ValueError('PTS source RIFE divergents')
        flow,mask=flow_file['flow'],flow_file['mask']
    h,w=a.shape[:2]
    if flow.shape!=(4,h//scale,w//scale) or mask.shape!=flow.shape[1:]:raise ValueError('shape flot RIFE/crop non alignée')
    y,x=np.mgrid[:h,:w];u=(x+.5)/scale-.5;v=(y+.5)/scale-.5
    f=[bilinear(channel,u,v)*scale for channel in flow];m=np.clip(bilinear(mask,u,v),0,1)
    wa=samples(a,x+f[0],y+f[1],cubic);wb=samples(b,x+f[2],y+f[3],cubic)
    return np.clip(wa*m[...,None]+wb*(1-m[...,None]),0,255)


def rectangle(shape,box,crop,scale):
    x,y,X,Y=box;ox,oy,_,_=crop;x,y,X,Y=[int(v*scale) for v in (x-ox,y-oy,X-ox,Y-oy)]
    out=np.zeros(shape,bool)
    if x<0 or y<0 or X>shape[1] or Y>shape[0] or min(X-x,Y-y)<=0:raise ValueError('rectangle de mesure hors raster')
    out[y:Y,x:X]=True;return out


def periodicity(rgb,mask,period):
    yy,xx=np.where(mask)
    if not len(xx):return None
    rgb=rgb[yy.min():yy.max()+1,xx.min():xx.max()+1];mask=mask[yy.min():yy.max()+1,xx.min():xx.max()+1]
    h,w=mask.shape;y,x=np.mgrid[:h,:w];q=x+period
    valid=mask&(q<w-1)&(bilinear(mask.astype(float),q,y)>=.999)
    if valid.sum()<64:return None
    v=rgb@BT709;a=v[valid];b=bilinear(v,q,y)[valid]
    corr=float(np.corrcoef(a,b)[0,1]) if a.std()>1e-8 and b.std()>1e-8 else None
    return {'samples':int(valid.sum()),'corr':corr,'mae_Y':float(abs(a-b).mean())}


def roi_measure(route,rife,truth,midlabels,sweep,evaluation,rois,crop,scale):
    out={}
    for name,roi in rois.items():
        box=rectangle(midlabels.shape,roi['box_work'],crop,scale)&evaluation
        eligible=box&(midlabels==roi['plane'])&~sweep;selected=eligible&(route['owners']==roi['plane'])
        r=difference_stats(rife,truth,eligible);g=difference_stats(route['image'],truth,eligible)
        available=int(eligible.sum());coverage=float(selected.sum()/max(available,1))
        data={'roi_pixels':int(box.sum()),'known_eligible_pixels':available,'selected_pixels':int(selected.sum()),'coverage_eligible':coverage,
              'coverage_whole_roi':float(selected.sum()/max(box.sum(),1)),'rife':r,'candidate':g,
              'target':bool(roi.get('target'))}
        if 'period_work' in roi:
            motion_period=roi['period_work']*scale
            data['periodicity']={label:periodicity(im,eligible,motion_period) for label,im in
                                 (('truth',truth),('rife',rife),('candidate',route['image']))}
        # Pas de victoire par 3 pixels ou par retrait des pixels gênants : marge fixée dans le manifeste.
        minimum=int(roi.get('min_known_work_area',128*96))*scale*scale
        data['pass']=bool(available>=minimum and coverage>=.5 and r and g and
                          g['mean_RGB']<r['mean_RGB'] and all(g[k]<=r[k] for k in ('p95_RGB','p99.9_RGB')))
        if 'periodicity' in data:
            p=data['periodicity'];rc,cc=[p[k]['corr'] if p[k] else None for k in ('rife','candidate')]
            data['pass']&=bool(rc is not None and cc is not None and cc>=rc-.01)
        out[name]=data
    return out


def endpoint_work(frame,base):
    rgb=np.asarray(array_at(frame['work_rgb'],base),dtype=np.float32)
    if rgb.ndim!=3 or rgb.shape[-1]!=3 or not np.isfinite(rgb).all():raise ValueError('RGB travail invalide/non fini')
    return rgb,label_at(frame['labels'],base,rgb.shape[:2])


def trial_run(trial,base,preview_dir=None):
    left,middle,right=[trial[k] for k in ('left','middle','right')]
    if len({left['id'],middle['id'],right['id']})!=3:raise ValueError('identités de trois sources distinctes requises')
    if trial['split']!='calibration' and not trial['split'].startswith('heldout'):raise ValueError('split oracle non déclaré')
    t=exact_fraction(left['pts_us'],middle['pts_us'],right['pts_us'])
    scale=int(trial['render_scale']);crop=tuple(trial['render_crop_work']);origin=crop[:2]
    if scale<1:raise ValueError('échelle source/warp non entière')
    wa,la=endpoint_work(left,base);wb,lb=endpoint_work(right,base)
    if wa.shape!=wb.shape:raise ValueError('sources de travail divergentes')
    fits,causal,perfect={}, {}, {}
    # IMPORTANT : toute estimation/validation causale est finie avant même de charger un RGB
    # ou un label du milieu. Les matrices oracle de ce dernier suivent un chemin distinct.
    for p in trial['planes']:
        k=int(p['id']);seed=p.get('causal_seed')
        if seed and seed['through_pts_us']>left['pts_us']:raise ValueError('seed utilise une frame après l’endpoint A')
        model=IDENTITY if seed is None else affine(seed['matrix'])
        fit=fit_endpoints(wa,wb,la,lb,k,model,int(trial.get('fit_stride',8)))
        m=fit.pop('matrix');fits[str(k)]={'seed':seed,**fit,'accepted_matrix':json_affine(m)}
        if m is not None:causal[k]=tuple(to_render(q,origin,scale) for q in split(m,t))
        if p.get('oracle_a_to_mid') is not None and p.get('oracle_mid_to_b') is not None:
            perfect[k]=tuple(to_render(affine(p[field]),origin,scale) for field in ('oracle_a_to_mid','oracle_mid_to_b'))
    # Le milieu peut apporter les labels oracle de visibilité et le RGB de score, mais ne modifie
    # ni fits, ni causal. Pour la future route automatique, ces labels seront aussi cachés.
    lm=label_at(middle['labels'],base,la.shape)
    a,truth,b=[np.asarray(array_at(frame['render_rgb'],base),dtype=np.float32) for frame in (left,middle,right)]
    if not all(np.isfinite(v).all() for v in (wa,wb,a,b,truth)):raise ValueError('RGB non fini dans une source')
    a,truth,b=[np.clip(v,0,255) for v in (a,truth,b)]
    la,lb,lm=[render_labels(v,crop,scale) for v in (la,lb,lm)]
    sweep=render_labels(label_at(trial['sweep'],base,wa.shape[:2])>0,crop,scale)
    if not np.all(sweep[(la==0)|(lb==0)|(lm==0)]):raise ValueError('sweep oracle ne contient pas les trois occupations observées de l’acteur')
    evaluate=rectangle(lm.shape,trial['analysis_rect_work'],crop,scale)
    if not a.shape[:2]==lm.shape==truth.shape[:2]==b.shape[:2]:raise ValueError('crop/scale des tenseurs SPAN divergents')
    rife=render_rife(trial['rife'],base,a,b,t,scale,left['id'],right['id'],[left['pts_us'],middle['pts_us'],right['pts_us']])
    perms={int(p['id']):render_labels(label_at(p['permission'],base,wa.shape[:2])>0,crop,scale)
           for p in trial['planes'] if p.get('permission') is not None}
    reports,internals={},{};previews={}
    roi_preview=next((v for k,v in trial['rois'].items() if 'pres_acteur' in k),None)
    if preview_dir is not None and roi_preview is not None:
        x,y,X,Y=roi_preview['box_work'];ox,oy=origin
        crop_slice=np.s_[(y-oy)*scale:(Y-oy)*scale,(x-ox)*scale:(X-ox)*scale]
        previews={'RIFE':rife[crop_slice].copy(),'Truth hidden':truth[crop_slice].copy()}
    for name,models,permission in (('causal_full',causal,None),('geometry_oracle_full',perfect,None),
                                   ('causal_permission',causal,perms),('geometry_oracle_permission',perfect,perms)):
        if permission is not None and not permission:
            reports[name]={'available':False,'reason':'permission du planificateur direct endpoint-only absente'};continue
        rendered=compose_oracle(a,b,rife,truth,la,lb,lm,sweep,models,float(t),permission,evaluate)
        r=rendered['report'];r['available']=bool(models);r['roi']=roi_measure(rendered,rife,truth,lm,sweep,evaluate,trial['rois'],crop,scale)
        targets=[v for v in r['roi'].values() if v['target']]
        r['quality_pass']=bool(models and targets and all(v['pass'] for v in targets) and r['protected_pixels_changed']==0 and
                               r['seam_pass'] and r['boundary_nondegradation'])
        r['models']={str(k):[json_affine(q) for q in m] for k,m in models.items()}
        reports[name]=r;internals[name]=(rendered['owners'],models,evaluate)
        if preview_dir is not None and roi_preview is not None and name in ('causal_full','geometry_oracle_full'):
            previews[name]=rendered['image'][crop_slice].copy()
    if previews:
        h,w=previews['RIFE'].shape[:2];panel=Image.new('RGB',(2*w,2*(h+20)));draw=ImageDraw.Draw(panel)
        for i,name in enumerate(('RIFE','causal_full','geometry_oracle_full','Truth hidden')):
            x,y=(i%2)*w,(i//2)*(h+20);draw.text((x+4,y+3),name,fill='white')
            if name in previews:panel.paste(Image.fromarray(np.rint(previews[name]).astype(np.uint8)),(x,y+20))
        panel.save(preview_dir/f'{left["id"]}-{right["id"]}.png')
    return {'name':trial['name'],'split':trial['split'],'source_ids':[left['id'],middle['id'],right['id']],
            'pts_us':[left['pts_us'],middle['pts_us'],right['pts_us']],'fraction':[t.numerator,t.denominator],
            'render_crop_work':list(crop),'render_scale':scale,'target_planes':sorted({v['plane'] for v in trial['rois'].values() if v.get('target')}),
            'fit_endpoint_only':fits,'routes':reports},internals


def temporal_between(previous,current,old,new):
    # Transport de milieu à milieu via la vraie source commune, sans interpolation de la carte.
    if (previous['source_ids'][2]!=current['source_ids'][0] or previous['pts_us'][2]!=current['pts_us'][0] or
        previous['render_crop_work']!=current['render_crop_work'] or previous['render_scale']!=current['render_scale']):return None
    out={}
    for route,(owners,models,domain) in new.items():
        if route not in old:continue
        past,prior_models,prior_domain=old[route];planes={}
        for k in models.keys()&prior_models.keys():
            a,b=past==k,owners==k
            if a.shape!=b.shape:continue
            m=composed(models[k][0],prior_models[k][1])
            planes[str(k)]={'both_nonempty':bool((a&prior_domain).any() and (b&domain).any()),
                            'flip_union':transported_flip(a,b,m,prior_domain,domain)}
        out[route]=planes
    return out


def selected_trials(manifest,args):
    return [t for t in manifest['trials'] if (not args.split or t['split'] in args.split) and
            (not args.left_id or t['left']['id'] in args.left_id)]


def missing_paths(trials,base):
    paths=set()
    def add(spec):
        if isinstance(spec,str):paths.add(path_at(base,spec))
        elif isinstance(spec,dict):
            for k in ('npy','npz','raw'):
                if k in spec:paths.add(path_at(base,spec[k]))
    for t in trials:
        for k in ('left','middle','right'):
            frame=t[k];add(frame['labels']);add(frame['render_rgb'])
            if k!='middle':add(frame['work_rgb'])
        add(t['rife']);add(t['sweep'])
        for p in t['planes']:add(p.get('permission'))
    return sorted(str(p) for p in paths if not p.is_file())


def annotation_previews(trials,base,out):
    """Images natives pour annoter et contrôler les contours, pas des entrées d'estimation supplémentaires."""
    out.mkdir(parents=True,exist_ok=False);seen=set()
    for trial in trials:
        for role in ('left','middle','right'):
            frame=trial[role];key=(frame['id'],frame['pts_us'])
            if key in seen:continue
            seen.add(key);rgb=np.asarray(array_at(frame['work_rgb'],base))
            if rgb.ndim!=3 or rgb.shape[-1]!=3:raise ValueError('source annotation hors RGB native')
            raw=np.rint(np.clip(rgb,0,255)).astype(np.uint8);name=f'f{frame["id"]:03}'
            Image.fromarray(raw).save(out/f'{name}-native.png')
            spec=frame['labels']
            if not isinstance(spec,str) or path_at(base,spec).is_file():
                labels=label_at(spec,base,raw.shape[:2]);overlay=raw.astype(np.float32)
                for k,color in ((0,(255,40,40)),(1,(30,230,90)),(2,(50,120,255))):
                    mask=labels==k;overlay[mask]=.65*overlay[mask]+.35*np.array(color)
                Image.fromarray(np.rint(overlay).astype(np.uint8)).save(out/f'{name}-labels-overlay.png')
    print(f'{len(seen)} sources natives en PNG, aucune estimation/warp',flush=True)


def summarize_routes(reports):
    held=[r for r in reports if r['split']!='calibration'];summary={}
    for route in ('causal_full','geometry_oracle_full','causal_permission','geometry_oracle_permission'):
        best=streak=0;previous_key=None
        for report in reports:
            group=report['split'],tuple(report['target_planes'])
            if group!=previous_key:streak=0
            previous_key=group
            if report['split']=='calibration' or not report['routes'][route].get('quality_pass'):streak=0;continue
            temporal=(report.get('temporal_from_previous') or {}).get(route,{})
            keys=[str(k) for k in report['target_planes']]
            if streak and keys and all(k in temporal and temporal[k]['both_nonempty'] and temporal[k]['flip_union']<=.05 for k in keys):streak+=1
            else:streak=1
            best=max(best,streak)
        summary[route]={'heldout_trials':len(held),'quality_pass_count':sum(bool(r['routes'][route].get('quality_pass')) for r in held),
                        'longest_stable_heldout':best,'heldout_gate':best>=3}
    return summary


def run_manifest(args):
    base=args.manifest.parent;manifest=json.loads(args.manifest.read_text())
    trials=selected_trials(manifest,args)
    if not trials:raise ValueError('aucun essai dans le périmètre choisi')
    if args.annotation_preview_dir is not None:
        annotation_previews(trials,base,args.annotation_preview_dir);return 0
    missing=missing_paths(trials,base)
    if args.check_manifest:
        print(json.dumps({'trials':len(trials),'missing_paths':missing,'ready':not missing},ensure_ascii=False,indent=2))
        return int(bool(missing))
    if missing:raise ValueError('préflight : entrées manquantes, voir --check-manifest : '+', '.join(missing))
    if args.preview_dir is not None:args.preview_dir.mkdir(parents=True,exist_ok=False)
    reports=[];previous=None;old=None
    for trial in trials:
        report,internals=trial_run(trial,base,args.preview_dir)
        if previous is not None:report['temporal_from_previous']=temporal_between(previous,report,old,internals)
        reports.append(report);previous,old=report,internals
        args.out.write_text(json.dumps({'complete':False,'trials':reports},ensure_ascii=False,indent=2)+'\n')
        print(report['name'],{k:v.get('quality_pass') for k,v in report['routes'].items()},flush=True)
    if not reports:raise ValueError('aucun essai dans le périmètre choisi')
    # Une réussite hors calibration est INDISPENSABLE ; ce rapport n'autorise pas un chemin runtime.
    result={'purpose':'oracle occupation, jamais prédiction causale de labels','complete':True,'trials':reports,'summary':summarize_routes(reports)}
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return 0


def nia_template(out,annotations):
    """Écrit uniquement un manifeste de chemins/provenances ; aucune extraction/image/fit.

    Les annotations humaines restent explicitement requises. La permission de
    vraie paire espacée n'est pas la composition des anciens masques adjacents.
    """
    source_dir=Path('/tmp/nia-decor/masque-fin');render_dir=Path('/tmp/nia-decor/deux-locaux/span-grillage')
    dump=ROOT/'build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/decode.log'
    pts={int(i):int(Decimal(p)*1_000_000) for i,p in re.findall(r'n:\s*(\d+)\s+pts:[^ ]+\s+pts_time:([0-9.]+)',dump.read_text())}
    model_file=Path('/tmp/nia-decor/deux-locaux/nia7-local-gap/ref.tsv')
    models=np.genfromtxt(model_file,names=True,delimiter='\t')
    def model(row,prefix):
        if row['cut'] or row['fade'] or not row['first' if prefix=='a' else 'second']:return None
        c=np.array([row[f'{prefix}{k}'] for k in range(6)])
        lin=np.array([[1+c[1]/480,c[2]/480],[c[4]/480,1+c[5]/480]])
        off=(np.array([c[0],c[3]])-(lin-np.eye(2))@np.array([480,270]))*2 # 960×540 flux → natif 1920×1080
        return lin,off
    def src(f):return {'id':f,'pts_us':pts[f],
        'work_rgb':{'raw':str(source_dir/'nia1920.rgb'),'dtype':'uint8','shape':[145,1080,1920,3],'index':f},
        'render_rgb':{'npy':str(render_dir/f'f{f}-span-wide.npy'),'value_scale':255},
        'labels':str(annotations/f'f{f:03}.labels.json')}
    trials=[]
    for split_name,starts in (('calibration',(35,37,39)),('heldout-1',(70,72,74,76,78,80)),('heldout-2',(90,92,94,96,98,100))):
        for a in starts:
            m,b=a+1,a+2;t=exact_fraction(pts[a],pts[m],pts[b]);planes=[]
            for k,prefix,name in ((1,'a','grille rapide'),(2,'b','décor lointain')):
                old=model(models[a-1],prefix);ma=model(models[a],prefix);mb=model(models[m],prefix)
                seed=None
                if old is not None:
                    ratio=(pts[b]-pts[a])/(pts[a]-pts[a-1]);pred=(np.eye(2)+ratio*(old[0]-np.eye(2)),ratio*old[1])
                    seed={'matrix':json_affine(pred),'through_pts_us':pts[a],'source_ids':[a-1,a],'provenance':str(model_file)}
                planes.append({'id':k,'name':name,'causal_seed':seed,'oracle_a_to_mid':json_affine(ma),
                               'oracle_mid_to_b':json_affine(mb),'permission':None})
            trials.append({'name':f'Nia f{a:03}→f{b:03} (f{m:03} cachée)','split':split_name,
                'left':src(a),'middle':src(m),'right':src(b),
                'render_scale':2,'render_crop_work':[0,704,1920,1080],'analysis_rect_work':[24,736,1896,1064],
                'fit_stride':12,'rife':{'npz':str(render_dir/f'rife-{a}-{b}-wide-pts-{t.numerator}-{t.denominator}.npz')},
                'planes':planes,'sweep':str(annotations/f'sweep-{a:03}-{b:03}.json'),
                'rois':{'grille_loin':{'box_work':[90,855,315,1005],'plane':1,'target':True,'period_work':14.8125},
                        'grille_pres_acteur_gauche':{'box_work':[640,800,830,1020],'plane':1,'target':True,'period_work':14.8125},
                        'grille_droite':{'box_work':[1280,800,1440,1020],'plane':1,'target':True}}})
    out.write_text(json.dumps({'fixture':'Nia E7 native SDR, TFix OFF, SPAN Balanced FP32 CPU, RIFE4.25 direct',
        'source_labels':'annotation requise, -1 inconnu, 0 acteur, 1 grille, 2 décor éloigné (si visible)',
        'permissions':'null = absence de rejeu direct sur endpoints espacés, jamais utiliser un masque voisin du vrai milieu',
        'trials':trials},ensure_ascii=False,indent=2)+'\n')
    print(f'{len(trials)} triplets planifiés, aucune image extraite (annotations + sweeps à remplir)',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--split',nargs='+',help='essais sélectionnés avant mesure : calibration ou holdout')
    p.add_argument('--left-id',type=int,nargs='+',help='triplets précis à exécuter, sans recherche a posteriori')
    p.add_argument('--check-manifest',action='store_true',help='liste des fichiers absents, aucun chargement d’image/fit')
    p.add_argument('--preview-dir',type=Path,help='crops près acteur : RIFE / causal / oracle / vraie source')
    p.add_argument('--annotation-preview-dir',type=Path,help='sources RGB natives pour annotation manuelle, sans fit ni rendu')
    p.add_argument('--nia-template',type=Path,help='sortir seulement le plan des 15 triplets, dossier annotations oracle à remplir')
    args=p.parse_args()
    if not args.check_manifest and args.annotation_preview_dir is None and (args.out is None or args.out.exists()):p.error('sortie neuve obligatoire')
    if args.nia_template is not None:
        if args.check_manifest or args.manifest is not None or args.annotation_preview_dir is not None:p.error('génération du manifeste distincte du contrôle/rejeu')
        nia_template(args.out,args.nia_template.resolve())
    else:
        if args.manifest is None:p.error('manifest obligatoire pour un calcul')
        raise SystemExit(run_manifest(args))
