"""Expérience de raccord sur captures GPU propres, appariées par PTS exact.

CPU diagnostic seulement. Une absence de preuve d'A n'est JAMAIS une
frontière physique : il faut un autre propriétaire positif, et le contour
de ce propriétaire projeté sous son propre mouvement dans les deux sources
doit tomber exactement sur le même bord que RIFE. La source n'est pas
recollée dans RIFE si la preuve ou le raccord manque.
"""
import argparse
from dataclasses import dataclass
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import re
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


region = load('raccord', 'raccord-region.py')
prop, rec, proof = region.prop, region.rec, region.proof
ROOT = rec.ROOT
FLOW_W, FLOW_H = 960, 540
NATIVE_W, NATIVE_H = 1920, 1080
UNKNOWN, A, B, HELD, NON_A = -1, 0, 1, 2, 3
IDENTITY = (np.eye(2), np.zeros(2))
PHYSICAL_BLOCK_SHARE = .75  # kFitMatched ; preuve positive de part d'autre
PHASE_GAP = .5
MIN_HISTORY, MAX_HISTORY = 6, 14  # ancre3 + au moins3 sources de validation


@dataclass(frozen=True)
class Match:
    off: Path
    on: Path
    source_a: Path
    source_b: Path
    pts: int
    frame: int
    numerator: int
    denominator: int


def source_pts(path):
    pattern = re.compile(r'n:\s*(\d+)\s+pts:[^ ]+\s+pts_time:([0-9.]+)')
    found = {}
    for line in path.read_text().splitlines():
        m = pattern.search(line)
        if m:
            found[int(Decimal(m.group(2)) * 1_000_000)] = int(m.group(1))
    return found


def captures(path, key):
    data = json.loads((path / 'appariements.json').read_text())
    if data.get('video_only_confirmed') is not True:
        raise ValueError(f'{path}: mode snapshot vidéo seule non attesté')
    if data.get('grade_order') is not None:
        raise ValueError(f'{path}: les captures PQ de diagnostic grade ne sont pas les RGB SDR de ce rejeu')
    return data['captures'][key]


def exact_mid(a, b, num, den, instant):
    # La cadence entière peut arrondir une fraction à la microseconde.
    return abs((a * den + (b - a) * num) - instant * den) <= den


def appariements(intermediates, sources, pts_to_frame):
    on = {r['pts_us']: r for r in captures(intermediates, 'on')}
    ss = sorted(captures(sources, 'off'), key=lambda r: r['pts_us'])
    out, rejected = [], []
    for r in captures(intermediates, 'off'):
        t = r['pts_us'];b = on.get(t)
        if b is None or any(r[k] != b[k] for k in ('left','right','t_num','t_den')):
            rejected.append((t,'OFF/ON non identiques'));continue
        num, den = r['t_num'], r['t_den']
        if not 0 < num < den:
            rejected.append((t,'pas une image synthétique'));continue
        choices = []
        for x,y in zip(ss,ss[1:]):
            pa,pb=x['pts_us'],y['pts_us']
            if x['t_num'] or y['t_num'] or x['left'] != x['right'] or y['left'] != y['right']:
                continue
            f=pts_to_frame.get(pa);g=pts_to_frame.get(pb)
            if f is not None and g == f+1 and exact_mid(pa,pb,num,den,t):choices.append((x,y,f))
        if len(choices) != 1:
            rejected.append((t,'sources consécutives exactes absentes ou ambiguës'));continue
        x,y,f=choices[0]
        out.append(Match(intermediates/r['file'],intermediates/b['file'],sources/x['file'],sources/y['file'],t,f,num,den))
    return sorted(out,key=lambda r:r.pts),rejected


def inverse(m):
    return prop.inv(m)


def compose(a,b):
    return a[0]@b[0],a[0]@b[1]+a[1]


def intermediate(m,t):
    return np.eye(2)+t*(m[0]-np.eye(2)),t*m[1]


def split_time(m,t,points,shape):
    a=prop.moved(inverse(intermediate(m,t)),points)
    return a.reshape(2,*shape),prop.moved(m,a).reshape(2,*shape)


def hypothesis_models(rows,pair):
    return [prop.affine([rows[pair][f'{name}{k}'] for k in range(6)],FLOW_W,FLOW_H) for name in ('a','b')] + [IDENTITY]


def relative_evidence(z,ref,target,hypotheses):
    """Une hypothèse ne peut gagner à égalité ; la preuve choisit A, B OU tenue."""
    inside=(z.x>=.5)&(z.x<=ref.shape[1]-.5)&(z.y>=.5)&(z.y<=ref.shape[0]-.5)
    denom=z.fractions(inside)
    comparisons=[z.residual(ref,target,m) for m in hypotheses]
    visible=np.logical_and.reduce([valid for _,valid in comparisons])&inside
    enough=(denom>0)&(z.fractions(visible)>=prop.GOOD*denom)
    err=[z.fractions(d*visible) for d,_ in comparisons]
    rejects=[z.fractions((d>=12)&visible)>=prop.BAD*denom for d,_ in comparisons]
    accept=[]
    for i in range(len(err)):
        others=[j for j in range(len(err)) if j!=i]
        accept.append(enough&(err[i]<=.5*np.minimum.reduce([err[j] for j in others]))&np.logical_and.reduce([rejects[j] for j in others]))
    active=np.stack(accept);label=np.full(active.shape[1:],UNKNOWN,np.int8)
    unique=active.sum(axis=0)==1
    label[unique]=active.argmax(axis=0)[unique]
    # Une classe logique de propriétaires possibles, pas une quatrième affine : chacun des deux
    # concurrents explique le RGB, tous deux réfutent A. Ils n'ont pas besoin de se réfuter mutuellement.
    # Ne jamais confondre la classe avec un témoin B ou tenue individuel, ni récupérer un aplat ambigu.
    bracket=enough&rejects[A]&(err[B]<=.5*err[A])&(err[HELD]<=.5*err[A])&~active[A]
    return label,bracket


def relative_labels(z,ref,target,hypotheses):
    return relative_evidence(z,ref,target,hypotheses)[0]


def project_owners(z,labels_a,labels_b,hypotheses,t,x,y,scaled_display,bracket_a=None,bracket_b=None):
    """Labels catégoriels = preuve de frontière ; grille resserrée = permission de poser G."""
    points=np.stack([((x+.5)/scaled_display).ravel(),((y+.5)/scaled_display).ravel()]);shape=x.shape
    raw=[];strong=[];coordinates=[];possible=[]
    for i,m in enumerate(hypotheses):
        a,b=split_time(m,t,points,shape);ax,ay=a;bx,by=b
        va=(ax>=0)&(ax<FLOW_W)&(ay>=0)&(ay<FLOW_H);vb=(bx>=0)&(bx<FLOW_W)&(by>=0)&(by<FLOW_H)
        ai=np.clip((ax/prop.SIDE).astype(int),0,labels_a.shape[1]-1);aj=np.clip((ay/prop.SIDE).astype(int),0,labels_a.shape[0]-1)
        bi=np.clip((bx/prop.SIDE).astype(int),0,labels_b.shape[1]-1);bj=np.clip((by/prop.SIDE).astype(int),0,labels_b.shape[0]-1)
        raw.append(va&vb&(labels_a[aj,ai]==i)&(labels_b[bj,bi]==i))
        strong.append(va&vb&(prop.gate(labels_a==i,ax,ay,prop.SIDE)>=.999)&(prop.gate(labels_b==i,bx,by,prop.SIDE)>=.999))
        if bracket_a is not None and bracket_b is not None and i in (B,HELD):
            # Les deux chemins de projection doivent chacun retourner aux deux preuves source.
            possible.append(va&vb&bracket_a[aj,ai]&bracket_b[bj,bi])
        coordinates.append(((ax*scaled_display-.5,ay*scaled_display-.5),(bx*scaled_display-.5,by*scaled_display-.5)))
    masks=np.stack(raw);owner=np.full(shape,UNKNOWN,np.int8);unique=masks.sum(axis=0)==1
    owner[unique]=masks.argmax(axis=0)[unique]
    if possible:
        assert len(possible)==2
        # A positif OU même potentiellement superposé interdit de classer non-A. Ce nouveau moyen
        # de prouver la frontière ne doit jamais changer le support certifié du plan à poser.
        group=possible[0]&possible[1]&~masks[A]&(owner==UNKNOWN)
        owner[group]=NON_A
    return owner,strong[A]&(owner==A),coordinates


def block_owners(owner,block):
    h,w=owner.shape;rows,cols=h//block,w//block
    # Un bloc qui mêle plusieurs hypothèses reste inconnu.
    out=np.full((rows,cols),UNKNOWN,np.int8)
    for k in (A,B,HELD,NON_A):
        enough=(owner==k).reshape(rows,block,cols,block).mean(axis=(1,3))>=PHYSICAL_BLOCK_SHARE
        out[enough]=k
    return out


def aligned_boundary(images,vertical,y,x,block,strip=3):
    """Pic de gradient RGB exactement au bord proposé, sous LE MOUVEMENT du propriétaire concurrent."""
    vectors=[]
    for im in images:
        if vertical:
            fragment=im[y:y+block,x-strip:x+strip];profile=fragment.mean(axis=0)
        else:
            fragment=im[y-strip:y+strip,x:x+block];profile=fragment.mean(axis=1)
        if len(profile)!=2*strip:return False
        d=np.diff(profile,axis=0);magn=np.max(abs(d),axis=1);peak=int(np.argmax(magn))
        # Pas de tolérance spatiale cachée : le pic doit tomber sur l'arête de blocs.
        if peak!=strip-1 or float(magn[peak])<12:return False
        vectors.append(d[peak])
    q=vectors[0];n=np.linalg.norm(q)
    return bool(n>0 and all(np.dot(q,p)>=.80*n*np.linalg.norm(p) for p in vectors[1:]))


def physical_boundaries(owner,warps,rife,block):
    cells=block_owners(owner,block);rows,cols=cells.shape
    px=np.zeros((rows,cols-1),bool);py=np.zeros((rows-1,cols),bool)
    def permitted(l,r):return (l==A and r in (B,HELD,NON_A)) or (r==A and l in (B,HELD,NON_A))
    def other(l,r):return r if l==A else l
    def witnesses(k):
        # Si B/tenue ne sont pas distinguables, les QUATRE projections doivent prouver le même
        # bord ; aucun choix meilleur score après la comparaison et aucun mélange de propriétaires.
        return [*warps[B],*warps[HELD],rife] if k==NON_A else [*warps[k],rife]
    for iy in range(rows):
        for ix in range(cols-1):
            l,r=cells[iy,ix],cells[iy,ix+1]
            if permitted(l,r):px[iy,ix]=aligned_boundary(witnesses(other(l,r)),True,iy*block,(ix+1)*block,block)
    for iy in range(rows-1):
        for ix in range(cols):
            l,r=cells[iy,ix],cells[iy+1,ix]
            if permitted(l,r):py[iy,ix]=aligned_boundary(witnesses(other(l,r)),False,(iy+1)*block,ix*block,block)
    return px,py


def unexplained_seams(alpha,g,rife,px,py,block):
    d=np.max(abs(g-rife),axis=-1)
    dx=abs(np.diff(alpha,axis=1))*np.maximum(d[:,:-1],d[:,1:]);dy=abs(np.diff(alpha,axis=0))*np.maximum(d[:-1],d[1:])
    hx=np.zeros(dx.shape,bool);hy=np.zeros(dy.shape,bool)
    for iy,ix in zip(*np.where(px)):hx[iy*block:(iy+1)*block,(ix+1)*block-1]=True
    for iy,ix in zip(*np.where(py)):hy[(iy+1)*block-1,ix*block:(ix+1)*block]=True
    return {'unproved_high':int(np.sum((dx>12)&~hx)+np.sum((dy>12)&~hy)),
            'physical_high':int(np.sum((dx>12)&hx)+np.sum((dy>12)&hy))}


def causal_history(rows,pair,roi):
    """Première longueur qui respecte la diversité ; ne pas en choisir une selon l'erreur RGB."""
    cx,cy=.5*(roi[0]+roi[2]),.5*(roi[1]+roi[3]);point=np.array([cx,cy])
    for length in range(MIN_HISTORY,MAX_HISTORY+1):
        first=pair-length+1
        if first<0:break
        history=rows[first:pair]
        if np.any((history['cut']>0)|(history['fade']>0)|(history['first']<=0)):continue
        models=[proof.v.affine([rows[i][f'a{k}'] for k in range(6)],scale=2) for i in range(first,pair)]
        m=IDENTITY;motion=[np.zeros(2)]
        for nxt in models:m=compose(nxt,m);motion.append(m[0]@point+m[1]-point)
        motion=np.array(motion);axis=int(np.ptp(motion[:,1])>np.ptp(motion[:,0]))
        phase_div=proof.phases_summary(motion[:,axis])
        if phase_div['distinct']>=proof.MIN_DISTINCT_PHASES and phase_div['max_gap']<=PHASE_GAP:return first,models
    return None


def transport_between(rows,before,current,scale,shape):
    # Milieu précédent → source A précédente → source A courante → nouvel instant.
    m=IDENTITY
    for p in range(before.frame,current.frame):m=compose(hypothesis_models(rows,p)[A],m)
    old=intermediate(hypothesis_models(rows,before.frame)[A],before.numerator/before.denominator)
    new=intermediate(hypothesis_models(rows,current.frame)[A],current.numerator/current.denominator)
    warp=compose(new,compose(m,inverse(old)))
    y,x=np.mgrid[:shape[0],:shape[1]];points=np.stack([((x+.5)/scale).ravel(),((y+.5)/scale).ravel()]);q=prop.moved(inverse(warp),points)
    return (q*scale-.5).reshape(2,*shape)


def diagnostic_texture(off,on,g,candidate,alpha):
    """ROI grille de la capture 003, fixé AVANT le nouveau calcul de régions."""
    h,w=alpha.shape; x0,x1,y0,y1=120*w//2560,420*w//2560,1140*h//1440,1340*h//1440
    sl=np.s_[y0:y1,x0:x1];selected=alpha[sl]
    ims=[off[sl],on[sl],g[sl],candidate[sl]]
    if ims[0].shape[:2]!=(200,300):
        ims=[rec.resize_float(im,300,200,Image.Resampling.LANCZOS) for im in ims]
    metrics={key:rec.texture_stats(im) for key,im in zip(('OFF','ON','G','candidate'),ims)}
    baseline,geometric,new=[metrics[k] for k in ('OFF','G','candidate')]
    # Pas de nouvelle énergie haute fréquence, ni de perte de périodicité AU-DELÀ des deux
    # témoins. G peut avoir une phase différente de RIFE tout en étant la vraie géométrie.
    supported=float((selected>=.999).mean())
    ok=texture_gate(supported,baseline,geometric,new)
    return {'roi_display':[x0,y0,x1,y1],'full_weight_share':supported,'phase_and_support_pass':bool(ok),
            'metrics':metrics,'mean_candidate_to_G':float(np.max(abs(ims[-1]-ims[2]),axis=-1).mean())},ims


def texture_gate(support,baseline,geometric,new):
    return (support>=.5 and new['period_corr']>=min(baseline['period_corr'],geometric['period_corr'])-.01
        and new['highfreq_energy']<=max(baseline['highfreq_energy'],geometric['highfreq_energy'])+1.)


def preview(path,ims):
    panel=Image.new('RGB',(600,440));draw=ImageDraw.Draw(panel)
    for i,(name,image) in enumerate(zip(('OFF réel','ON réel','G pur approché','Candidat cohérent'),ims)):
        x=i%2*300;y=i//2*220
        panel.paste(Image.fromarray(np.rint(np.clip(image,0,255)).astype(np.uint8)),(x,y+20));draw.text((x+4,y+4),name,fill='white')
    panel.save(path)


def qualify_scene(match,rows,rgb,native,block,previous=None,preview_dir=None,non_a_group=False):
    f=match.frame;data=rows[f];t=match.numerator/match.denominator
    if f<=0 or data['cut'] or data['fade'] or not data['first'] or not data['second']:
        return {'pts':match.pts,'reason':'pas deux preuves valides ou coupe'},None
    images=[np.asarray(Image.open(p),dtype=np.float32) for p in (match.off,match.on,match.source_a,match.source_b)]
    assert all(im.shape==images[0].shape for im in images)
    off,on,sa,sb=images;h,w=off.shape[:2]
    if h%block or w%block or abs(w/FLOW_W-h/FLOW_H)>1e-6:
        return {'pts':match.pts,'reason':'géométrie de capture incompatible'},None
    scale=w/FLOW_W;y,x=np.mgrid[:h,:w];z=prop.Zone(0,0,FLOW_W,544)
    hypotheses=hypothesis_models(rows,f);prior=hypothesis_models(rows,f-1)
    a,b,p=[prop.box(np.asarray(rgb[i],dtype=np.float64),1) for i in (f,f+1,f-1)]
    la,group_a=relative_evidence(z,a,b,hypotheses);past,group_past=relative_evidence(z,a,p,[inverse(m) for m in prior]);la[la!=past]=UNKNOWN
    lb,group_b=relative_evidence(z,b,a,[inverse(m) for m in hypotheses]);group_a&=group_past
    if rows[f-1]['cut'] or rows[f-1]['fade'] or not rows[f-1]['first'] or not rows[f-1]['second']:
        group_a[:]=False # ne jamais exporter un groupe depuis une hypothèse antérieure invalide
    owner,strong,coordinates=project_owners(z,la,lb,hypotheses,t,x,y,scale,
                                            group_a if non_a_group else None,group_b if non_a_group else None)
    warps=[(rec.sample(sa,qa),rec.sample(sb,qb)) for qa,qb in coordinates]
    wa,wb=warps[A];g=(1-t)*wa+t*wb
    # Le masque coarse a déjà subi le balayage du planificateur. Le supplément RGB n'autorise jamais hors de lui.
    raw=np.fromfile(Path('/tmp/nia-decor/deux-locaux/nia7-local-gap/masks')/f'{f:03}.mask',np.uint8).reshape(2,34,60)[A]>0
    clean=np.zeros_like(raw)
    for c in region.comp.components(raw):
        if len(c)>=16:
            for row,col in c:clean[row,col]=True
    mask=prop.gate(clean,(x+.5)/scale,(y+.5)/scale,16);allowed=(mask>=.999)&strong
    px,py=physical_boundaries(owner,warps,off,block)
    cells=block_owners(owner,block);group_cells=cells==NON_A
    group_edges=int((px&(group_cells[:,:-1]|group_cells[:,1:])).sum()+(py&(group_cells[:-1,:]|group_cells[1:,:])).sum())
    flat=region.flat_transport(g,off,np.max(abs(wa-wb),axis=-1),mask>0)
    evidence_cache={}
    def qualifies(box):
        # Toute la composante, bbox dérivé de la topologie ; jamais rectangle choisi pour son score.
        roi=tuple(int(c*2/scale) for c in box)
        if box in evidence_cache:return evidence_cache[box]
        if roi[2]-roi[0]<96 or roi[3]-roi[1]<96 or (roi[2]-roi[0])*(roi[3]-roi[1])<128*96:
            result={'pass':False,'reason':'support source insuffisant','roi':roi}
        else:
            history=causal_history(rows,f,roi)
            if history is None:result={'pass':False,'reason':'diversité de phase ou continuité absente','roi':roi}
            else:
                first,models=history;source=[native[i].astype(np.float32) for i in range(first,f+1)]
                p=proof.evaluate_atlas(source,models,roi);result={'roi':roi,'history_first':first,**{k:v for k,v in p.items() if k!='frames'}}
        evidence_cache[box]=result;return result
    minimum=max(64,int(128*96*(scale/2)**2/block**2))
    alpha,components,_=region.partition(g,off,allowed,block=block,strip=2,minimum=minimum,physical_x=px,physical_y=py,qualify=qualifies,flat=flat)
    s=unexplained_seams(alpha,g,off,px,py,block);before_reject=dict(s)
    if s['unproved_high']:
        # Aucune couture inexpliquée tolérée, même si une autre frontière est physiquement certifiée.
        alpha[:]=0;s=unexplained_seams(alpha,g,off,px,py,block)
    candidate=np.clip(off+alpha[:,:,None]*(g-off),0,255)
    support={'full_weight_pixels':int((alpha>=.999).sum()),'feather_pixels':int(((alpha>0)&(alpha<.999)).sum()),
             'outside_permission_pixels':int(((alpha>0)&~allowed).sum())}
    texture,ims=diagnostic_texture(off,on,g,candidate,alpha)
    if preview_dir is not None:preview(preview_dir/f'{match.pts}.png',ims)
    result={'pts':match.pts,'frame':f,'fraction':[match.numerator,match.denominator],
        'owner_share':{str(k):float((owner==k).mean()) for k in (A,B,HELD,NON_A,UNKNOWN)},
        'mask_A':float((mask>=.999).mean()),'allowed':float(allowed.mean()),'physical_edges':int(px.sum()+py.sum()),'physical_group_edges':group_edges,
        'components':[c for c in components if c['blocks']>=minimum],
        'coverage':float(alpha.mean()),'support':support,'texture_grillage':texture,
        'seam':region.seam(alpha,g,off),'seam_proof':s,'seam_proof_before_reject':before_reject,
        'new_delta_rgb_mean':float(np.max(abs(candidate-off),axis=-1).mean()),
        'current_ON_delta_rgb_mean':float(np.max(abs(on-off),axis=-1).mean())}
    if previous is not None:
        prior_match,prior_alpha=previous;q=transport_between(rows,prior_match,match,scale,alpha.shape)
        old=rec.bilinear(prior_alpha,q[0],q[1]);inside=(q[0]>=0)&(q[0]<w)&(q[1]>=0)&(q[1]<h)
        union=np.maximum(alpha,old)*inside
        result['transported_flip_fraction']=float(np.sum(abs(alpha-old)*inside)/max(np.sum(union),1e-9))
        result['both_nonempty']=bool(alpha.any() and prior_alpha.any())
    return result,(match,alpha)


def run(args):
    clip=Path('build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128')
    matches,rejected=appariements(args.intermediates,args.sources,source_pts(clip/'decode.log'))
    rows=np.genfromtxt('/tmp/nia-decor/deux-locaux/nia7-local-gap/ref.tsv',names=True,delimiter='\t')
    rgb=np.memmap('/tmp/nia-decor/masque-fin/nia.rgb',np.uint8,mode='r',shape=(145,FLOW_H,FLOW_W,3))
    native=np.memmap('/tmp/nia-decor/masque-fin/nia1920.rgb',np.uint8,mode='r',shape=(145,NATIVE_H,NATIVE_W,3))
    out=[];previous=None
    if args.preview_dir is not None:args.preview_dir.mkdir(parents=True,exist_ok=False)
    for match in matches:
        result,previous=qualify_scene(match,rows,rgb,native,args.block,previous,args.preview_dir,args.non_a_group);out.append(result)
    # Porte finale, fixée avant lecture : au moins trois PTS successifs avec région G non vide et
    # un transport qui ne remplace pas plus de 5% de sa propre union, zéro couture non prouvée.
    stable=0;best=0;fractions=set();best_fractions=0;passed=False
    for r in out:
        if (not r.get('coverage') or r.get('seam_proof',{}).get('unproved_high',1)
            or not r.get('texture_grillage',{}).get('phase_and_support_pass')):
            stable=0;fractions=set();continue
        if stable and r.get('both_nonempty') and r.get('transported_flip_fraction',1)<=.05:stable+=1
        else:stable=1;fractions=set()
        fractions.add(tuple(r['fraction']))
        best_fractions=max(best_fractions,len(fractions));passed|=(stable>=3 and len(fractions)>=3)
        best=max(best,stable)
    result={'route':'non-A-group' if args.non_a_group else 'proprietaires-distincts',
            'matches':len(matches),'rejected':rejected,'longest_stable':best,'distinct_fractions_stable':best_fractions,'pass':passed,'captures':out}
    print(json.dumps(result,indent=2));args.output.write_text(json.dumps(result,indent=2)+'\n')


class Checks(unittest.TestCase):
    def test_exact_pts(self):
        self.assertTrue(exact_mid(1266557000,1266599000,5,7,1266587000))
        self.assertFalse(exact_mid(1266557000,1266599000,5,7,1266587100))

    def test_positive_physical_boundary_never_unknown(self):
        h,w,block=16,32,8;owner=np.full((h,w),A,np.int8);owner[:,16:]=HELD
        edge=np.zeros((h,w,3));edge[:,16:]=[80,20,150]  # RGB, même si luma presque identique
        same={A:(edge,edge),HELD:(edge,edge),B:(edge,edge)}
        px,py=physical_boundaries(owner,same,edge,block)
        self.assertTrue(px[:,1].all());self.assertFalse(py.any())
        owner[:,16:]=UNKNOWN;px,_=physical_boundaries(owner,same,edge,block);self.assertFalse(px.any())

    def test_shifted_rife_edge_is_not_physical(self):
        h,w=16,32;owner=np.full((h,w),A,np.int8);owner[:,16:]=HELD
        edge=np.zeros((h,w,3));edge[:,16:]=[90,80,40];shift=np.zeros_like(edge);shift[:,18:]=[90,80,40]
        same={A:(edge,edge),HELD:(edge,edge),B:(edge,edge)}
        px,_=physical_boundaries(owner,same,shift,8);self.assertFalse(px.any())
        same[HELD]=(edge,shift);px,_=physical_boundaries(owner,same,edge,8);self.assertFalse(px.any())

    def test_only_physical_high_seam_accepted(self):
        h,w=16,32;alpha=np.zeros((h,w));alpha[:,:16]=1;g=np.zeros((h,w,3));r=np.full_like(g,100.)
        px=np.zeros((2,3),bool);py=np.zeros((1,4),bool)
        self.assertEqual(unexplained_seams(alpha,g,r,px,py,8)['unproved_high'],16)
        px[:,1]=True;s=unexplained_seams(alpha,g,r,px,py,8);self.assertEqual(s['unproved_high'],0);self.assertEqual(s['physical_high'],16)

    def test_three_hypotheses_refuse_ambiguous_flat(self):
        z=prop.Zone(0,0,64,64);flat=np.full((64,64,3),70.)
        hypotheses=[prop.affine(prop.translate(3),64,64),prop.affine(prop.translate(1.7),64,64),IDENTITY]
        label,group=relative_evidence(z,flat,flat,hypotheses)
        self.assertTrue(np.all(label==UNKNOWN));self.assertFalse(group.any())

    def test_three_hypotheses_hold_actor_not_fast_plane(self):
        z=prop.Zone(0,0,256,128);a,_=prop.synthetic_frame(256,128,0,130);b,_=prop.synthetic_frame(256,128,3,130)
        hypotheses=[prop.affine(prop.translate(3),256,128),prop.affine(prop.translate(1.7),256,128),IDENTITY]
        label=relative_labels(z,a,b,hypotheses)
        # Cœur actor x120:136/y48:64 (loin de toute frontière) : ne jamais le prendre pour A.
        self.assertTrue(np.all(label[6:8,15:17]!=A));self.assertTrue(np.any(label[6:8,15:17]==HELD))

    def test_history_crossing_cut_never_succeeds(self):
        fields=[(f'a{k}','f8') for k in range(6)]+[('first','f8'),('cut','f8'),('fade','f8')]
        rows=np.zeros(20,dtype=fields);rows['a0']=2.95;rows['first']=1;rows['cut'][12]=1
        # Toute fenêtre d'au moins six sources à f15 franchit la coupure.
        self.assertIsNone(causal_history(rows,15,(100,300,300,500)))

    def test_no_minuscule_or_speckled_candidate(self):
        off={'period_corr':.957,'highfreq_energy':13.9};g={'period_corr':.95,'highfreq_energy':14.}
        prior_bad={'period_corr':.698,'highfreq_energy':26.}
        self.assertTrue(texture_gate(.95,off,g,g));self.assertFalse(texture_gate(.005,off,g,g))
        self.assertFalse(texture_gate(.95,off,g,prior_bad))

    def test_non_a_positive_without_distinguishing_b_held(self):
        z=prop.Zone(0,0,64,64);rng=np.random.default_rng(332)
        texture=rng.uniform(0,255,(64,64,3))
        hypotheses=[prop.affine(prop.translate(4),64,64),prop.affine(prop.translate(.005),64,64),IDENTITY]
        label,group=relative_evidence(z,texture,texture,hypotheses)
        self.assertTrue(np.all(label[1:-1,1:-1]==UNKNOWN));self.assertTrue(group[1:-1,1:-1].all())
        # Une texture effectivement transportée par A doit toujours être exclue de la classe.
        moved=np.roll(texture,4,axis=1);label,group=relative_evidence(z,texture,moved,hypotheses)
        self.assertTrue(np.all(label[1:-1,1:-1]==A));self.assertFalse(group[1:-1,1:-1].any())

    def test_non_a_boundary_requires_all_four_sources_and_rife(self):
        h,w=16,32;owner=np.full((h,w),A,np.int8);owner[:,16:]=NON_A
        # Contraste RGB isoluminant approximé : luma seule ne verrait pas cette frontière.
        edge=np.zeros((h,w,3));edge[:,:16]=[150,0,0];edge[:,16:]=[0,44.59,0]
        shift=np.zeros_like(edge);shift[:,:18]=[150,0,0];shift[:,18:]=[0,44.59,0]
        warps=[(edge,edge),(edge,edge),(edge,edge)]
        px,_=physical_boundaries(owner,warps,edge,8);self.assertTrue(px[:,1].all())
        for k in (B,HELD):
            for source in (0,1):
                bad=list(warps);changed=list(bad[k]);changed[source]=shift;bad[k]=tuple(changed)
                px,_=physical_boundaries(owner,bad,edge,8);self.assertFalse(px.any())
        px,_=physical_boundaries(owner,warps,shift,8);self.assertFalse(px.any())

    def test_non_a_projected_under_both_models_without_expanding_a(self):
        z=prop.Zone(0,0,64,64);x,y=np.meshgrid(np.arange(32,40),np.arange(16,24));shape=(8,8)
        hypotheses=[prop.affine(prop.translate(12),64,64),prop.affine(prop.translate(16),64,64),IDENTITY]
        la=np.full(shape,UNKNOWN,np.int8);lb=la.copy();ga=np.ones(shape,bool);gb=ga.copy()
        # Les deux chemins sont valides, même si aucun propriétaire individuel n'est certifié.
        owner,strong,_=project_owners(z,la,lb,hypotheses,.5,x,y,1.,ga,gb)
        self.assertTrue(np.all(owner==NON_A));self.assertFalse(strong.any())
        # Le chemin inverse B retourne à x24:32 dans A mais le chemin tenue retourne à x32:40.
        ga[:,3]=False
        owner,strong,_=project_owners(z,la,lb,hypotheses,.5,x,y,1.,ga,gb)
        self.assertTrue(np.all(owner==UNKNOWN));self.assertFalse(strong.any())
        # Un propriétaire A déjà positif ne peut être renommé non-A, même dans un cas contradictoire.
        ga[:]=True;la[:]=A;lb[:]=A
        owner,strong,_=project_owners(z,la,lb,hypotheses,.5,x,y,1.,ga,gb)
        self.assertTrue(np.all(owner==A));self.assertTrue(strong.all())
        # Même avec une preuve de groupe en excès, ne pas remplacer un B positif préexistant.
        la[:]=B;lb[:]=B
        owner,strong,_=project_owners(z,la,lb,hypotheses,.5,x,y,1.,ga,gb)
        self.assertTrue(np.all(owner==B));self.assertFalse(strong.any())


if __name__=='__main__':
    if '--test' in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--intermediates',type=Path,required=True);parser.add_argument('--sources',type=Path,required=True)
        parser.add_argument('--output',type=Path,required=True);parser.add_argument('--block',type=int,choices=(4,8),default=8)
        parser.add_argument('--preview-dir',type=Path)
        parser.add_argument('--non-a-group',action='store_true',help='preuve de frontière sous les DEUX mouvements concurrents, gardes inchangées')
        parser.add_argument('--confirm-clean',action='store_true',required=True)
        run(parser.parse_args())
