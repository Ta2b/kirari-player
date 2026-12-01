"""Union et flips pondérés des deux preuves locales indépendantes, sans carte primaire."""
import json
from pathlib import Path
import numpy as np
root=Path('/tmp/nia-decor/deux-locaux')
base=Path('/tmp/nia-decor/masque-fin/baseline')
w,h=960,540
y,x=np.mgrid[.5:h:2,.5:w:2]
rois={'full':np.ones(x.shape,bool),'left':(x>=320)&(x<415)&(y>=400)&(y<510),
      'right':(x>=640)&(x<720)&(y>=400)&(y<510),'fence':(x>=40)&(x<360)&(y>=425)&(y<500),
      'score':(x>=40)&(x<340)&(y>=135)&(y<295),'upper':(x>=40)&(x<340)&(y>=30)&(y<110)}
def gate(grid,x,y):
  u=np.clip(x/16-.5,0,59);v=np.clip(y/16-.5,0,33);ix,iy=u.astype(int),v.astype(int);jx,jy=np.minimum(ix+1,59),np.minimum(iy+1,33);fx,fy=u-ix,v-iy
  return np.clip(2*((1-fy)*((1-fx)*grid[iy,ix]+fx*grid[iy,jx])+fy*((1-fx)*grid[jy,ix]+fx*grid[jy,jx]))-1,0,1)*((x>=0)&(x<w)&(y>=0)&(y<h))
def transport(row,pre):
  m=[row[f'{pre}{k}'] for k in range(6)];s=.5*max(w,h);a,b,d,e=1+m[1]/s,m[2]/s,m[4]/s,1+m[5]/s;ox=m[0]-(m[1]*w+m[2]*h)*.5/s;oy=m[3]-(m[4]*w+m[5]*h)*.5/s
  return (e*(x-ox)-b*(y-oy))/(a*e-b*d),(-d*(x-ox)+a*(y-oy))/(a*e-b*d)
all_stats={}
for name,prefixes,indices in [('baseline',('m','p'),(2,4)),('nia7-combined',('a','b'),(0,1)),('nia7-local-gap',('a','b'),(0,1))]:
 folder=base if name=='baseline' else root/name;data=np.genfromtxt(folder/'ref.tsv',names=True,delimiter='\t');res={};prev=None
 for pair in range(13,120):
  m=np.fromfile(folder/'masks'/f'{pair:03}.mask',np.uint8).reshape(-1,34,60)[list(indices)]
  a,b=[gate(grid,x,y) for grid in m];union=a+b
  metrics={'a':a,'b':b,'union':union}
  if prev is not None:
   pa,pb=[gate(g,*transport(data[pair-1],pre)) for g,pre in zip(prev,prefixes)]
   metrics.update({'flip_a':abs(a-pa),'flip_b':abs(b-pb),'flip_union':abs(union-np.clip(pa+pb,0,1))})
  for key,img in metrics.items():
   for roi,sel in rois.items():res.setdefault(key+'_'+roi,[]).append(float(img[sel].mean()*100))
  prev=m
 all_stats[name]={k:{'p50':float(np.median(v)),'p95':float(np.percentile(v,95)),'mean':float(np.mean(v))} for k,v in res.items()}
 print(name,'\n'+'\n'.join(roi+' '+ ' '.join(f'{k}={all_stats[name][k+"_"+roi]["p50"]:.2f}' for k in ['a','b','union','flip_a','flip_b','flip_union']) for roi in rois))
(root/'metrics.json').write_text(json.dumps(all_stats,indent=2)+'\n')
