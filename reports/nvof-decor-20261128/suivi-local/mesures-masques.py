"""Comparaisons à géométrie identique, masques avant garde RGB. Pas de source oracle."""
import json
from pathlib import Path
import numpy as np

root = Path('/tmp/nia-decor/masque-fin')
w, h = 960, 540
y, x = np.mgrid[.5:h:2, .5:w:2]
rois = {'full': np.ones_like(x,dtype=bool),
        'left': (x>=320)&(x<415)&(y>=400)&(y<510),
        'right': (x>=640)&(x<720)&(y>=400)&(y<510),
        'fence': (x>=40)&(x<360)&(y>=425)&(y<500),
        'score': (x>=40)&(x<340)&(y>=135)&(y<295)}

def read(name,side,pair):
    rows,cols=(h+side-1)//side,(w+side-1)//side
    return np.fromfile(root/name/'masks'/f'{pair:03}.mask',np.uint8).reshape(5,rows,cols)

def gate(grid, side, x, y):
    vx=np.clip(x/side-.5,0,grid.shape[1]-1); vy=np.clip(y/side-.5,0,grid.shape[0]-1)
    ix,iy=vx.astype(int),vy.astype(int)
    jx,jy=np.minimum(ix+1,grid.shape[1]-1),np.minimum(iy+1,grid.shape[0]-1)
    fx,fy=vx-ix,vy-iy
    val=(grid[iy,ix]*(1-fx)+grid[iy,jx]*fx)*(1-fy)+(grid[jy,ix]*(1-fx)+grid[jy,jx]*fx)*fy
    return np.clip(2*val-1,0,1)*((x>=0)&(x<w)&(y>=0)&(y<h))

def transport(row,prefix):
    a,b,c,d,e,f=[row[f'{prefix}{k}'] for k in range(6)]
    scale=.5*max(w,h)
    aa,bb,dd,ee=1+b/scale,c/scale,e/scale,1+f/scale
    ox,oy=a-(b*w+c*h)*.5/scale,d-(e*w+f*h)*.5/scale
    det=aa*ee-bb*dd
    return (ee*(x-ox)-bb*(y-oy))/det, (-dd*(x-ox)+aa*(y-oy))/det

def roi_mean(v):
    return {label:float(v[roi].mean()*100) for label,roi in rois.items()}

def summarize(samples):
    return {k:{'mean': float(np.mean(v)), 'p50': float(np.median(v)), 'p95': float(np.percentile(v,95)), 'max':float(np.max(v))} for k,v in samples.items()}

def record(out,metric,v):
    for label,value in roi_mean(v).items():out.setdefault(metric+'_'+label,[]).append(value)

base=np.genfromtxt(root/'baseline'/'ref.tsv',names=True,delimiter='\t')
all_stats={}
for name,side in [('baseline',16),('v2-16',16),('v2-8',8),('hybride8',8)]:
    data=np.genfromtxt(root/name/'ref.tsv',names=True,delimiter='\t')
    out={};prev=None
    for pair in range(13,120):
        m=read(name,side,pair)
        assert int(data[pair]['secondary_tiles'])==m[2].sum()
        assert int(data[pair]['primary_after'])==m[4].sum()
        assert np.all(m[2]+m[4]<=1)
        proof,secondary,initial,primary=[gate(m[k],side,x,y) for k in [0,2,3,4]]
        union=secondary+primary
        for label,val in [('proof',proof),('secondary',secondary),('initial',initial),('primary',primary),('union',union),('union_binary',union>0.5)]:
            record(out,label,val)
        if prev is not None:
            prev_p=transport(base[pair-1],'p')
            prev_s=transport(data[pair-1],'m')
            old_s=gate(prev[2],side,*prev_s)
            old_p=gate(prev[4],side,*prev_p)
            old_proof=gate(prev[0],side,*prev_s)
            for label,val in [('flip_proof',abs(proof-old_proof)),('flip_secondary',abs(secondary-old_s)),('flip_primary',abs(primary-old_p)),('flip_union',abs(union-np.clip(old_s+old_p,0,1))),('flip_roles',abs(primary-old_p)+abs(secondary-old_s))]:
                record(out,label,val)
        prev=m
    all_stats[name]=summarize(out)
    print(name,flush=True)
    for label in ['full','left','right','fence','score']:
        print(label, ' | '.join(f'{key}: {all_stats[name][key+"_"+label]["p50"]:.2f}' for key in ['proof','secondary','initial','primary','union','flip_proof','flip_secondary','flip_primary','flip_union','flip_roles']),flush=True)
(root/'metrics.json').write_text(json.dumps(all_stats,indent=2)+'\n')
