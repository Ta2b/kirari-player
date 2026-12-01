"""Écart couleur du transport à t=.5, RGB source avant SPAN et non vérité intermédiaire."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path.cwd()/'tools/bench/qualite/scene_secondary_spike'))
from guard import cubic

root=Path('/tmp/nia-decor/masque-fin')
w,h=960,540
yy,xx=np.mgrid[:h:2,:w:2]
factor=2 if len(sys.argv)>1 and sys.argv[1]=='full' else 1
rgb=np.memmap(root/('nia1920.rgb' if factor==2 else 'nia.rgb'),np.uint8,mode='r',shape=(145,h*factor,w*factor,3))
luma=np.memmap('build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/lumas.raw',np.uint8,mode='r',shape=(145,h,w))
data=np.genfromtxt(root/'baseline'/'ref.tsv',names=True,delimiter='\t')
hybrid=np.genfromtxt(root/'hybride8'/'ref.tsv',names=True,delimiter='\t')
def gate(name,side,pair):
    rows,cols=(h+side-1)//side,(w+side-1)//side
    grid=np.fromfile(root/name/'masks'/f'{pair:03}.mask',np.uint8).reshape(5,rows,cols)[2]
    x=np.clip((xx+.5)/side-.5,0,cols-1);y=np.clip((yy+.5)/side-.5,0,rows-1)
    ix=x.astype(int);iy=y.astype(int);jx=np.minimum(ix+1,cols-1);jy=np.minimum(iy+1,rows-1)
    fx=x-ix;fy=y-iy
    val=(grid[iy,ix]*(1-fx)+grid[iy,jx]*fx)*(1-fy)+(grid[jy,ix]*(1-fx)+grid[jy,jx]*fx)*fy
    return np.clip(2*val-1,0,1)
results=[]
for pair in range(13,120):
    old=gate('baseline',16,pair);new=gate('hybride8',8,pair)
    selected=(old+new)>0
    x,y=xx[selected],yy[selected]
    mats={k:v[selected] for k,v in {'base':old,'hybrid':new,'added':np.maximum(new-old,0),'lost':np.maximum(old-new,0)}.items()}
    if not len(x):continue
    model=np.array([hybrid[pair][f'm{k}'] for k in range(6)])
    if old.any() and not np.allclose([data[pair][f'm{k}'] for k in range(6)],model,atol=1e-4):raise ValueError(pair)
    scale=.5*max(w,h)
    linear=np.array([[1+model[1]/scale,model[2]/scale],[model[4]/scale,1+model[5]/scale]])
    offset=np.array([model[0],model[3]])-(linear-np.eye(2))@np.array([w*.5,h*.5])
    inv=np.linalg.inv(np.eye(2)+.5*(linear-np.eye(2)))
    coords=inv@(np.stack([x+.5,y+.5])-.5*offset[:,None]);other=linear@coords+offset[:,None]
    ax,ay=coords*factor-.5;bx,by=other*factor-.5
    va=(ax>=0)&(ay>=0)&(ax<=w*factor-1)&(ay<=h*factor-1);vb=(bx>=0)&(by>=0)&(bx<=w*factor-1)&(by<=h*factor-1)
    both=va&vb;inside=va|vb
    la,lb=coords-.5,other-.5
    yd=abs(cubic(luma[pair],*la)-cubic(luma[pair+1],*lb))
    delta=np.stack([cubic(rgb[pair,:,:,channel],ax,ay)-cubic(rgb[pair+1,:,:,channel],bx,by) for channel in range(3)])
    rgbd=np.max(abs(delta),axis=0);rgby=abs(np.array([.2126,.7152,.0722])@delta)
    # Même loi 4–12 du noyau ; codes Y TV pour la comparaison historique, RGB PC pour le diagnostic.
    y_rej=np.clip((yd-4)/8,0,1)*both;r_rej=np.clip((rgbd-4)/8,0,1)*both;y_rgb_rej=np.clip((rgby-4)/8,0,1)*both
    isolate=both&(yd<=4)&(rgby<=4)&(rgbd>=12)
    for name,weight in mats.items():
        for region,roi in {'full': np.ones(x.shape,dtype=bool),'left':(x>=320)&(x<415)&(y>=400)&(y<510),
                           'right':(x>=640)&(x<720)&(y>=400)&(y<510),'fence':(x>=40)&(x<360)&(y>=425)&(y<500)}.items():
            v=weight*inside*roi;total=v.sum()
            if total<=0:continue
            results.append({'pair':pair,'mask':name,'region':region,'weight':float(total),
                            'Y_refused':float(v@y_rej/total*100),'RGB_Y_refused':float(v@y_rgb_rej/total*100),'RGB_refused':float(v@r_rej/total*100),
                            'isoluma':float(v@isolate/total*100),'one_source':float(v@(va^vb)/total*100)})
(root/('rgb-full.json' if factor==2 else 'rgb.json')).write_text(json.dumps(results,indent=2)+'\n')
for mask in ['base','hybrid','added','lost']:
 for roi in ['full','left','right','fence']:
  rs=[r for r in results if r['mask']==mask and r['region']==roi]
  if rs:
   print(mask,roi,len(rs), ' | '.join(f'{k}={np.median([r[k] for r in rs]):.4f} (max {np.max([r[k] for r in rs]):.4f})' for k in ['Y_refused','RGB_Y_refused','RGB_refused','isoluma','one_source']))
