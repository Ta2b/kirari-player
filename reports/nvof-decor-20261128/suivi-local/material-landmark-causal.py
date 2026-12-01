"""Nia — tester la phase par le support structurel, et non par le motif périodique lui-même.

Diagnostic CPU sources natives seules. Le seuil Otsu fixe un témoin binaire des montants/rails
dans des boîtes annotées sur la source f37 ; il ne segmente PAS le décor à composer. Les fit
entiers et holdouts sont ceux de l'oracle antérieur, mais recherche horizontale couvrant une
période. Les vrais milieux f48/60/96 ne participent pas aux fits de leurs endpoints.
"""
import importlib.util
import json
from pathlib import Path
import re
from decimal import Decimal

import numpy as np
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
HIST=Path('/tmp/nia-decor/deux-locaux/nia7-local-gap')
NATIVE=Path('/tmp/nia-decor/masque-fin/nia1920.rgb')
DECODE=ROOT/'build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/decode.log'
EVENTS=(50,62,98)
ANCHOR=37
# Boîtes fixées après examen de la seule source f37 : grand montant oblique et deux jonctions
# rail/montant vertical. Ni le motif de treillis intérieur ni le personnage ne servent au fit.
LANDMARKS=((5,710,78,850),(188,750,260,846),(382,750,454,846))
ROIS={'loin':(90,855,315,1005),'près_acteur_gauche':(640,855,800,1005)}
SEARCH=(16,4)  # au moins une période horizontale native 14.8125, axe vertical précédent borné
STRIDE,RADIUS=8,4
BT709=np.array([.2126,.7152,.0722])


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


oracle=load('oracle','oracle-calques-causal.py')
phase=load('phase','porte-region-spectrale.py')
v=phase.v


def pts_map():
    pat=re.compile(r'n:\s*(\d+)\s+pts:[^ ]+\s+pts_time:([0-9.]+)')
    return {int(m[1]):int(Decimal(m[2])*1000000) for m in pat.finditer(DECODE.read_text())}


def model(row,plane='a'):
    return v.affine([row[f'{plane}{k}'] for k in range(6)],scale=2)


def apply(m,p):return p@m[0].T+m[1]


def fraction(m,r):return np.eye(2)+r*(m[0]-np.eye(2)),r*m[1]


def rebase(m,origin):return m[0],m[0]@origin+m[1]-origin


def unbase(m,origin):return m[0],m[1]+origin-m[0]@origin


def corners(box):
    x0,y0,x1,y1=box
    return np.array([[x0,y0],[x1,y0],[x0,y1],[x1,y1]],float)


def transformed_box(m,box):
    p=apply(m,corners(box));lo=np.floor(p.min(axis=0)).astype(int);hi=np.ceil(p.max(axis=0)).astype(int)
    return (*lo,*hi)


def otsu(y):
    h=np.bincount(np.clip(np.rint(y),0,255).astype(int),minlength=256).astype(float)
    mass=np.cumsum(h);total=mass[-1]; moment=np.cumsum(h*np.arange(256));mean=moment[-1]
    denom=mass*(total-mass);valid=denom>0
    value=np.full(256,-np.inf);value[valid]=(total*moment[valid]-mean*mass[valid])**2/denom[valid]
    if not valid.any():raise ValueError('pas de contraste de structure')
    return int(np.argmax(value))


def labels(boxes,origin,shape):
    result=np.full(shape,-1,np.int8);ox,oy=origin
    for x0,y0,x1,y1 in boxes:result[y0-oy:y1-oy,x0-ox:x1-ox]=1
    return result


def structural_fit(native,rows,pts,cumulative,threshold,a,b):
    # Seed de la dernière paire qui FINIT à A. Aucun modèle ayant vu le vrai milieu.
    ratio=(pts[b]-pts[a])/(pts[a]-pts[a-1]);seed=fraction(model(rows[a-1],'a'),ratio)
    other=fraction(model(rows[a-1],'b'),ratio)
    boxes_a=[transformed_box(cumulative[a],x) for x in LANDMARKS]
    boxes_b=[transformed_box(seed,x) for x in boxes_a]
    xy=np.array(boxes_a+boxes_b);ox,oy=np.maximum(xy[:,:2].min(axis=0)-5,0);ex,ey=np.minimum(xy[:,2:].max(axis=0)+5,[1920,1080]);origin=np.array([ox,oy])
    raw_a=np.asarray(native[a,oy:ey,ox:ex],np.float32);raw_b=np.asarray(native[b,oy:ey,ox:ex],np.float32)
    ma=np.repeat(((raw_a@BT709)>threshold)[...,None]*255.,3,axis=2)
    mb=np.repeat(((raw_b@BT709)>threshold)[...,None]*255.,3,axis=2)
    la=labels(boxes_a,origin,ma.shape[:2]);lb=labels(boxes_b,origin,mb.shape[:2])
    fit=oracle.fit_endpoints(ma,mb,la,lb,1,rebase(seed,origin),STRIDE,SEARCH,RADIUS)
    learned=fit.pop('matrix');candidate=unbase(learned,origin) if learned else None
    centers=np.concatenate([corners(r) for r in boxes_a])
    if candidate:
        estimate=apply(candidate,centers);dist=lambda m:float(np.sqrt(np.mean(np.sum((apply(m,centers)-estimate)**2,axis=1))))
        distances={'material_history':dist(seed),'other_history':dist(other),'static':dist((np.eye(2),np.zeros(2)))}
        identity=distances['material_history']<min(distances['other_history'],distances['static'])
    else:distances=None;identity=False
    fit.update(ends=[a,b],seed_through=a,seed=oracle.json_affine(seed),candidate_global=oracle.json_affine(candidate),
               identity_closer_to_history=bool(identity),distances=distances,boxes_a=boxes_a,boxes_b=boxes_b)
    return (candidate if identity else None),fit,seed


def points(box):
    x0,y0,x1,y1=box;y,x=np.mgrid[y0:y1,x0:x1]
    return np.stack([x+.5,y+.5],axis=-1)


def sample(im,p):
    # Crop local autour de la vraie empreinte, pas une conversion de l'image entière.
    lo=np.maximum(np.floor(p.min(axis=(0,1))).astype(int)-3,0);hi=np.minimum(np.ceil(p.max(axis=(0,1))).astype(int)+4,[1920,1080])
    x0,y0=lo;x1,y1=hi
    if not ((p[...,0]>=1.5)&(p[...,0]<=1918.5)&(p[...,1]>=1.5)&(p[...,1]<=1078.5)).all():return None
    return v.rec.sample(np.asarray(im[y0:y1,x0:x1],np.float32),(p-lo-.5).transpose(2,0,1))


def metric(pred,truth):
    raw=v.metrics(pred,truth);low=v.metrics(v.analytic.box(pred,3),v.analytic.box(truth,3))
    return {'raw':raw,'lowpass':low,'existing_closure_pass':bool(raw['corr_Y']>=phase.MIN_CORR and low['mean_RGB']<=phase.MAX_MEAN_LOWPASS and low['p95_RGB']<=phase.MAX_P95_LOWPASS)}


def prior_support(a,points_a,rows):
    mask=np.fromfile(HIST/'masks'/f'{a-1:03}.mask',np.uint8).reshape(2,34,60)[0]>0
    p=apply(v.inv(model(rows[a-1])),points_a.reshape(-1,2))/2
    # Empreinte conservative de la lecture bilinéaire des tuiles sous retour dans l'ancienne source.
    x,y=p[:,0]/16-.5,p[:,1]/16-.5;ix=np.floor(x).astype(int);iy=np.floor(y).astype(int)
    good=(ix>=0)&(iy>=0)&(ix+1<60)&(iy+1<34)
    i=np.where(good)[0];good[i]&=mask[iy[i],ix[i]]&mask[iy[i]+1,ix[i]]&mask[iy[i],ix[i]+1]&mask[iy[i]+1,ix[i]+1]
    return float(good.mean())


def evaluate(native,rows,pts,cumulative,a,b,m,box,hidden=None):
    if m is None:return {'available':False}
    p=points(box);pa=apply(cumulative[a],p.reshape(-1,2)).reshape(p.shape);pb=apply(m,pa.reshape(-1,2)).reshape(p.shape)
    ia=sample(native[a],pa);ib=sample(native[b],pb)
    if ia is None or ib is None:return {'available':False,'reason':'hors image'}
    result={'available':True,'prior_coarse_footprint_share':prior_support(a,pa,rows),'endpoint_closure':metric(ia,ib)}
    if hidden is not None:
        t=(pts[hidden]-pts[a])/(pts[b]-pts[a]);middle=apply(fraction(m,t),pa.reshape(-1,2)).reshape(p.shape)
        true=sample(native[hidden],middle);held_a=sample(native[a],middle);held_b=sample(native[b],middle)
        if true is not None and held_a is not None and held_b is not None:
            g=(1-t)*ia+t*ib
            result['hidden']={'source':hidden,'fraction':t,'G':metric(g,true),'A_transport':metric(ia,true),'B_transport':metric(ib,true),'held_A':metric(held_a,true),'held_B':metric(held_b,true)}
    return result


def history_phase(native,cumulative,box,first,last):
    center=np.mean(corners(box),axis=0);moves=[];spectral=[]
    for f in range(first,last+1):
        moved=apply(cumulative[f],center[None,:])[0];moves.append(moved)
        x0,y0,x1,y1=transformed_box(cumulative[f],box)
        if x0<0 or y0<0 or x1>1920 or y1>1080:return {'pass':False,'reason':'hors cadre'}
        spectral.append(v.bandwidth(np.asarray(native[f,y0:y1,x0:x1],np.float32)))
    moves=np.asarray(moves);axis=int(np.argmax(np.ptp(moves,axis=0)));diversity=phase.phases_summary(moves[:,axis])
    return {'frames':[first,last],'diversity':diversity,'nyquist_max':max(spectral),
            'pass':bool(max(spectral)<=phase.MAX_NYQUIST and diversity['distinct']>=phase.MIN_DISTINCT_PHASES and diversity['max_gap']<=phase.MAX_PHASE_GAP)}


def synthetics():
    # La recherche doit recouvrir l'alias horizontal, contrairement à une fenêtre trop étroite ±3.
    y,x=np.mgrid[:64,:128];lattice=np.repeat((((x%12)<6)*255.)[...,None],3,axis=-1)
    lab=np.ones(x.shape,np.int8);seed=(np.eye(2),np.array([12.,0.]))
    test=oracle.fit_endpoints(lattice,lattice,lab,lab,1,seed,STRIDE,SEARCH,RADIUS)
    if test['pass']:raise AssertionError('motif exact périodique faussement identifié')
    return {'periodic_alias_rejected':True,'forward':test['forward'],'backward':test['backward']}


def main(out):
    native=np.memmap(NATIVE,np.uint8,mode='r',shape=(145,1080,1920,3));all_rows=np.genfromtxt(HIST/'ref.tsv',names=True,delimiter='\t');rows={int(r['pair']):r for r in all_rows};pts=pts_map()
    vals=np.concatenate([(np.asarray(native[ANCHOR,y0:y1,x0:x1],np.float32)@BT709).ravel() for x0,y0,x1,y1 in LANDMARKS]);threshold=otsu(vals)
    cumulative={ANCHOR:(np.eye(2),np.zeros(2))}
    for f in range(ANCHOR,max(EVENTS)+1):cumulative[f+1]=v.compose(model(rows[f]),cumulative[f])
    result={'scope':'fit support structurel binaire source-only, pas visibilité sémantique ni décision produit','threshold_source_f37_otsu':threshold,'landmarks_f37':LANDMARKS,'search':SEARCH,'stride':STRIDE,'radius':RADIUS,'synthetics':synthetics(),'events':[]}
    for f in EVENTS:
        # Le milieu antérieur f−2 est indisponible au fit. Sa validation est ensuite accessible
        # avant la décision de f→f+1 ; aucune ancienne affine traversant ce milieu n'est utilisée.
        h,hr,hs=structural_fit(native,rows,pts,cumulative,threshold,f-3,f-1)
        m,mr,ms=structural_fit(native,rows,pts,cumulative,threshold,f,f+1)
        item={'event':f,'hidden':f-2,'prior_fit':hr,'current_fit':mr,'rois':{}}
        for name,box in ROIS.items():
            history=history_phase(native,cumulative,box,f-8,f-1)
            held=evaluate(native,rows,pts,cumulative,f-3,f-1,h,box,f-2)
            current=evaluate(native,rows,pts,cumulative,f,f+1,m,box)
            # Rapporter en parallèle le simple extrapolé d'avant, jamais promu à la place d'un fit refusé.
            held_seed=evaluate(native,rows,pts,cumulative,f-3,f-1,hs,box,f-2)
            current_seed=evaluate(native,rows,pts,cumulative,f,f+1,ms,box)
            positive=bool(history['pass'] and held.get('hidden',{}).get('G',{}).get('existing_closure_pass') and
                          current.get('endpoint_closure',{}).get('existing_closure_pass') and held.get('prior_coarse_footprint_share')==1 and current.get('prior_coarse_footprint_share')==1)
            item['rois'][name]={'history':history,'heldout_fit':held,'current_fit':current,'heldout_seed_only':held_seed,'current_seed_only':current_seed,
                                'source_geometry_phase_pass':positive,'composition_admitted':False,'reason':'identité/visibilité pixel+trajet/raccord de la composante non prouvés'}
        result['events'].append(item);out.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x)+'\n')
        print(f, 'fit hidden/current',hr['pass'],mr['pass'],'identity',hr['identity_closer_to_history'],mr['identity_closer_to_history'], 'phase gate',[(n,r['source_geometry_phase_pass']) for n,r in item['rois'].items()],flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.out)
