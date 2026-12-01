"""Qualification conservatrice de l'extension près du dessin, CPU uniquement.

On garde deux plans distincts. Les petits îlots A sont exclus, les nouveaux
masques fins doivent s'ancrer au plan A grossier, les gains seuls doivent
vérifier la propriété RGB des DEUX sources, et B reste prioritaire en conflit.
Les gardes du planificateur actuel ont déjà été appliquées aux masques d'entrée.
Ici on mesure au milieu, avant SPAN, sans changer la garde du lecteur.
"""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).parent


def load_module(name,base):
    spec=importlib.util.spec_from_file_location(name,HERE/base);mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod);return mod


prop=load_module('preuve_propriete','preuve-propriete.py')
prop.RELATIVE=True
comp=load_module('composantes_plan','composantes-plan.py')
from guard import cubic,bilinear

ROOT=Path('/tmp/nia-decor/deux-locaux')
MASK_ROOT=Path('/tmp/nia-decor/masque-fin')
BT709=np.array([.2126,.7152,.0722])


def filter_small(grid,minimum=16):
    """Aire minimale à la grille16 ; jamais ajout d'une cellule."""
    out=np.zeros(grid.shape,bool)
    for component in comp.components(grid):
        if len(component)>=minimum:
            for row,col in component:out[row,col]=True
    return out


def expand(grid,shape):
    """Même origine de grille ; les cellules partielles de bord sont conservées."""
    return np.repeat(np.repeat(grid,2,axis=0),2,axis=1)[:shape[0],:shape[1]]


def anchored(fine,coarse_a,coarse_b):
    """Retirer les conflits avant de mesurer la connexité (une passerelle B ne doit rien relier)."""
    parent_a=expand(coarse_a,fine.shape);parent_b=expand(coarse_b,fine.shape)
    admissible=fine&~parent_b;out=np.zeros_like(admissible)
    for component in comp.components(admissible):
        if any(parent_a[row,col] for row,col in component):
            for row,col in component:out[row,col]=True
    return out


def add_only(base,fine,other,ownership):
    """La grille fine peut modifier la frontière bilinéaire ; on exclut aussi les conflits au pixel."""
    change=np.maximum(0,fine-base)*ownership*(other==0)
    return base+change,change


def compose(a,b):return a[0]@b[0],a[0]@b[1]+a[1]


def half(m):return np.eye(2)+.5*(m[0]-np.eye(2)),.5*m[1]


def from_previous_mid(previous,current):
    """Ancien milieu → frame A courante (M_prev / M_prev,.5), puis milieu courant."""
    return compose(half(current),compose(previous,prop.inv(half(previous))))


def transport_previous(z,mask,previous,current):
    x,y=prop.moved(prop.inv(from_previous_mid(previous,current)),z.points).reshape(2,*z.vshape)
    u=(x-z.x0-.5)/prop.STRIDE;v=(y-z.y0-.5)/prop.STRIDE
    return bilinear(mask,u,v)*((u>=0)&(v>=0)&(u<=mask.shape[1]-1)&(v<=mask.shape[0]-1))


def native_gate(z,model,rgb_a,rgb_b,used):
    """Photométrie brute au vrai milieu : Y actuelle et max RGB diagnostic, avant SPAN."""
    selected=used>0;out_y=np.zeros_like(used);out_rgb=np.zeros_like(used)
    if not selected.any():return out_y,out_rgb
    p=z.points[:,selected.ravel()];a=prop.moved(prop.inv(half(model)),p);b=prop.moved(model,a)
    ax,ay=2*a-.5;bx,by=2*b-.5;h,w=rgb_a.shape[:2]
    va=(ax>=0)&(ay>=0)&(ax<=w-1)&(ay<=h-1);vb=(bx>=0)&(by>=0)&(bx<=w-1)&(by<=h-1)
    diff=np.stack([cubic(rgb_a[:,:,k],ax,ay)-cubic(rgb_b[:,:,k],bx,by) for k in range(3)],axis=-1)
    y=np.clip((abs(diff@BT709)-4)/8,0,1);rgb=np.clip((np.max(abs(diff),axis=-1)-4)/8,0,1)
    # Une seule source dans l'image est acceptable au même titre que la primitive actuelle.
    both=va&vb;inside=va|vb;out_y[selected]=(1-y*both)*inside;out_rgb[selected]=(1-rgb*both)*inside
    return out_y,out_rgb


def run():
    small_rgb=np.memmap(MASK_ROOT/'nia.rgb',np.uint8,mode='r',shape=(145,540,960,3))
    native=np.memmap(MASK_ROOT/'nia1920.rgb',np.uint8,mode='r',shape=(145,1080,1920,3))
    rows=np.genfromtxt(ROOT/'nia7-local-gap'/'ref.tsv',names=True,delimiter='\t')
    z=prop.Zone(32,64,736,536);x,y=z.x,z.y
    roi={'zone':np.ones_like(x,bool),'fence':(x>=40)&(x<360)&(y>=425)&(y<500),
         'left':(x>=320)&(x<415)&(y>=400)&(y<510),'right':(x>=640)&(x<720)&(y>=400)&(y<510),
         'score':(x>=40)&(x<340)&(y>=135)&(y<295),'actor95':prop.annotation95(z)}
    model=lambda i,p:prop.affine([rows[i][f'{p}{k}'] for k in range(6)],960,540)
    prev,a=prop.box(np.asarray(small_rgb[13],float),1),prop.box(np.asarray(small_rgb[14],float),1)
    history=None;measure=[];summary={};pair_end=int(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1].isdigit() else 120
    for pair in range(14,pair_end):
        b=prop.box(np.asarray(small_rgb[pair+1],float),1);ma,mb=model(pair,'a'),model(pair,'b')
        pa,pb=model(pair-1,'a'),model(pair-1,'b')
        if rows[pair]['cut'] or rows[pair]['fade'] or not rows[pair]['first'] or not rows[pair]['second']:
            history=None;prev,a=a,b;continue
        ownership,*_=z.ownership(prev,a,b,ma,mb,pa,pb)
        coarse_a,coarse_b=np.fromfile(ROOT/'nia7-local-gap'/'masks'/f'{pair:03}.mask',np.uint8).reshape(2,34,60).astype(bool)
        fine=np.fromfile(MASK_ROOT/'hybride8'/'masks'/f'{pair:03}.mask',np.uint8).reshape(5,68,120)[2].astype(bool)
        clean=filter_small(coarse_a);f=anchored(fine,clean,coarse_b)
        ga=prop.gate(coarse_a,x,y,16);gb=prop.gate(coarse_b,x,y,16);gc=prop.gate(clean,x,y,16);gf=prop.gate(f,x,y,8)
        ga0,add0=add_only(gc,gf,gb,np.ones_like(gc));gap,add=add_only(gc,gf,gb,ownership)
        stable=np.zeros_like(add) if history is None else np.minimum(add,transport_previous(z,history['add_raw'],pa,ma))
        vals={'temoin_local':ga,'petits_ilots':gc,'ancree':ga0,'verifiee':gap,'verifiee_stable':gc+stable}
        ay,ar=native_gate(z,ma,native[pair],native[pair+1],np.maximum(ga,ga0));by,br=native_gate(z,mb,native[pair],native[pair+1],gb)
        # Toutes les routes testées partagent B exactement ; aucun gain n'a le droit de recouvrir son poids.
        assert all(not np.any((v>0)&(gb>0)) for v in vals.values())
        assert np.all(gap+1e-8>=gc) and np.all(gap<=ga0+1e-8)
        a_eff={k:v*ay for k,v in vals.items()};a_rgb={k:v*ar for k,v in vals.items()};b_eff=gb*by;b_rgb=gb*br
        for name,v in vals.items():
            union=v+gb;ey=a_eff[name]+b_eff;er=a_rgb[name]+b_rgb
            flip_a=flip_u=flip_ey=None
            if history is not None:
                last=transport_previous(z,history['vals'][name],pa,ma);lb=transport_previous(z,history['b'],pb,mb)
                flip_a=abs(v-last);flip_u=abs(union-np.clip(last+lb,0,1))
                ly=transport_previous(z,history['a_eff'][name],pa,ma);lby=transport_previous(z,history['b_eff'],pb,mb)
                flip_ey=abs(ey-np.clip(ly+lby,0,1))
            for key,mask in roi.items():
                if key=='actor95' and pair!=95:continue
                record=dict(pair=pair,roi=key,route=name,a=float(v[mask].mean()*100),union=float(union[mask].mean()*100),
                            a_y=float(a_eff[name][mask].mean()*100),union_y=float(ey[mask].mean()*100),
                            a_rgb=float(a_rgb[name][mask].mean()*100),union_rgb=float(er[mask].mean()*100))
                if flip_a is not None:
                    record.update(flip_a=float(flip_a[mask].mean()*100),flip_union=float(flip_u[mask].mean()*100),flip_union_y=float(flip_ey[mask].mean()*100))
                measure.append(record)
        history={'vals':vals,'b':gb,'add_raw':add,'a_eff':a_eff,'b_eff':b_eff};prev,a=a,b
    for key in roi:
        for name in vals:
            sample=[v for v in measure if (v['roi'],v['route'])==(key,name)]
            if not sample:continue
            summary[f'{key}_{name}']={f:float(np.median([p[f] for p in sample if f in p])) for f in sample[-1] if f not in ('pair','roi','route')}
    (ROOT/'extensions.json').write_text(json.dumps({'summary':summary,'pairs':measure},indent=2)+'\n')
    for name,v in summary.items():print(name,' '.join(f'{k}={x:.2f}' for k,x in v.items()),flush=True)


class Checks(unittest.TestCase):
    def test_removal_isolated_and_anchor(self):
        a=np.zeros((6,8),bool);a[:4,:4]=True;a[5,7]=True;b=np.zeros_like(a)
        clean=filter_small(a);self.assertEqual(clean.sum(),16);self.assertFalse(clean[5,7])
        f=expand(clean,(12,16));f[0,8:11]=True;f[11,15]=True
        good=anchored(f,clean,b);self.assertTrue(good[0,10]);self.assertFalse(good[11,15])

    def test_conflict_cannot_bridge_or_overlap(self):
        a=np.zeros((3,6),bool);a[:,0]=True;b=np.zeros_like(a);b[:,2]=True
        fine=np.ones((6,12),bool);good=anchored(fine,a,b)
        self.assertTrue(np.all(good[:,:4]));self.assertFalse(good[:,4:].any())
        base=np.array([[1.,0.,.5]]);other=np.array([[0.,.1,0.]])
        out,change=add_only(base,np.ones_like(base),other,np.ones_like(base))
        np.testing.assert_array_equal(out,[[1.,0.,1.]])
        np.testing.assert_array_equal(change,[[0.,0.,.5]])

    def test_ownership_veto_and_no_expansion_outside_proof(self):
        base=np.array([[.5,0.,.4,1.]])
        fine=np.array([[.1,1.,0.,1.]]);ownership=np.array([[1.,0.,1.,1.]])
        out,_=add_only(base,fine,np.zeros_like(base),ownership)
        np.testing.assert_array_equal(out,base)

    def test_exact_mid_transport_translation(self):
        previous=prop.affine(prop.translate(2),32,32);current=prop.affine(prop.translate(4),32,32)
        a,b=from_previous_mid(previous,current);np.testing.assert_array_equal(a,np.eye(2));np.testing.assert_array_equal(b,[3,0])

    def test_odd_fine_border(self):
        a=np.array([[0,0],[0,0],[0,1]],bool);b=np.zeros_like(a);fine=np.zeros((5,3),bool);fine[4,2]=True
        got=anchored(fine,a,b);self.assertEqual(got.shape,(5,3));self.assertEqual(got.sum(),1);self.assertTrue(got[4,2])


if __name__=='__main__':
    if '--test' in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:run()
