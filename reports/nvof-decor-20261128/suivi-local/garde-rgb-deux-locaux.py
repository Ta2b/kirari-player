"""Écart au milieu de paire sur RGB natif 1920 (avant SPAN)."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path.cwd()/'tools/bench/qualite/scene_secondary_spike'))
from guard import cubic,bilinear
root=Path('/tmp/nia-decor/deux-locaux')
clip=root/'nia7-local-gap'
rows=np.genfromtxt(clip/'ref.tsv',names=True,delimiter='\t')
rgb=np.memmap('/tmp/nia-decor/masque-fin/nia1920.rgb',np.uint8,mode='r',shape=(145,1080,1920,3))
w,h=960,540
yy,xx=np.mgrid[:h:2,:w:2]
out=[]
for pair in range(13,120):
  masks=np.fromfile(clip/'masks'/f'{pair:03}.mask',np.uint8).reshape(2,34,60)
  for mi,prefix in enumerate(['a','b']):
    weight=np.clip(2*bilinear(masks[mi],(xx+.5)/16-.5,(yy+.5)/16-.5)-1,0,1)
    selected=weight>0
    if not selected.any():continue
    weight=weight[selected];x,y=xx[selected],yy[selected]
    m=[rows[pair][f'{prefix}{k}'] for k in range(6)];s=.5*max(w,h)
    linear=np.array([[1+m[1]/s,m[2]/s],[m[4]/s,1+m[5]/s]]);offset=np.array([m[0],m[3]])-(linear-np.eye(2))@np.array([w*.5,h*.5])
    inv=np.linalg.inv(np.eye(2)+.5*(linear-np.eye(2)))
    aa=inv@(np.stack([x+.5,y+.5])-.5*offset[:,None]);bb=linear@aa+offset[:,None]
    ax,ay=2*aa-.5;bx,by=2*bb-.5
    va=(ax>=0)&(ay>=0)&(ax<=2*w-1)&(ay<=2*h-1);vb=(bx>=0)&(by>=0)&(bx<=2*w-1)&(by<=2*h-1)
    both=va&vb;inside=va|vb
    delta=np.array([cubic(rgb[pair,:,:,c],ax,ay)-cubic(rgb[pair+1,:,:,c],bx,by) for c in range(3)])
    yd=abs(np.array([.2126,.7152,.0722])@delta);rd=np.max(abs(delta),axis=0)
    yrej=np.clip((yd-4)/8,0,1)*both;rrej=np.clip((rd-4)/8,0,1)*both;iso=both&(yd<=4)&(rd>=12)
    for label,roi in {'full':np.ones(x.shape,bool),'table':(x>=40)&(x<340)&(y>=135)&(y<295),'fence':(x>=40)&(x<360)&(y>=425)&(y<500),'actor-box':(x>=400)&(x<560)&(y>=80)&(y<520),'left':(x>=320)&(x<415)&(y>=400)&(y<510)}.items():
      v=weight*inside*roi;total=v.sum()
      if total<=0:continue
      out.append(dict(pair=pair,plane=prefix,roi=label,weight=float(total),y_refused=float(v@yrej/total*100),rgb_refused=float(v@rrej/total*100),isoluma=float(v@iso/total*100)))
summary={}
for p in ['a','b']:
 for roi in ['full','table','fence','actor-box','left']:
  r=[s for s in out if s['plane']==p and s['roi']==roi]
  if r:
   metrics={k:{'median':float(np.median([s[k] for s in r])),'max':float(np.max([s[k] for s in r]))} for k in ['weight','y_refused','rgb_refused','isoluma']}
   summary[p+'_'+roi]={'pairs':len(r),**metrics};print(p,roi,len(r),' '.join(f'{k}={v["median"]:.3f} (max {v["max"]:.3f})' for k,v in metrics.items()))
(root/'rgb-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'rgb-local-gap.json').write_text(json.dumps(out,indent=2)+'\n')
