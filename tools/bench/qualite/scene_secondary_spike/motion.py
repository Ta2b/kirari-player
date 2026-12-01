import sys
import numpy as np
from pathlib import Path
root=Path(sys.argv[1])
ps=sorted((root/'frames').glob('*.y'))
frames=np.array([np.fromfile(p,np.uint8).reshape(540,960) for p in ps],np.float32)

def blur(a,r=1):
 p=np.pad(a,((r,r),(r,r)),mode='edge');s=np.pad(p,((1,0),(1,0))).cumsum(0).cumsum(1);n=2*r+1
 return (s[n:,n:]-s[:-n,n:]-s[n:,:-n]+s[:-n,:-n])/(n*n)

def sample(p,x,y):
 x=np.clip(x,0,p.shape[1]-1.001);y=np.clip(y,0,p.shape[0]-1.001);ix=x.astype(int);iy=y.astype(int);fx=x-ix;fy=y-iy
 return (1-fy)*((1-fx)*p[iy,ix]+fx*p[iy,ix+1])+fy*((1-fx)*p[iy+1,ix]+fx*p[iy+1,ix+1])

def translate(a,b,roi,guess=None,radius=10):
 x0,y0,x1,y1=roi;y,x=np.mgrid[y0:y1:2,x0:x1:2];ar=a[y,x]
 # Recherche entière avec un gradient de robustesse ; la phase est ambiguë sur le grillage.
 if guess is None: guess=(0,0)
 candidates=[]
 for dy in range(int(round(guess[1]))-2,int(round(guess[1]))+3):
  for dx in range(int(round(guess[0]))-radius,int(round(guess[0]))+radius+1):
   e=ar-b[y+dy,x+dx];e=e-np.median(e);candidates.append((np.mean(np.minimum(e*e,100)),dx,dy))
 _,dx,dy=min(candidates);d=np.array([dx,dy],float)
 for _ in range(15):
  z=sample(b,x+d[0],y+d[1]);gx=(sample(b,x+d[0]+.5,y+d[1])-sample(b,x+d[0]-.5,y+d[1]));gy=(sample(b,x+d[0],y+d[1]+.5)-sample(b,x+d[0],y+d[1]-.5));e=ar-z;e-=np.median(e)
  g=np.column_stack((gx.ravel(),gy.ravel()));e=e.ravel();w=np.minimum(1,3/(abs(e)+1e-5));h=g.T@(g*w[:,None]);v=g.T@(e*w)
  try: step=np.linalg.solve(h+np.eye(2)*1e-6,v)
  except np.linalg.LinAlgError:break
  step=np.clip(step,-1,1);d+=step
  if np.linalg.norm(step)<1e-4:break
 e=ar-sample(b,x+d[0],y+d[1]);return d,float(np.mean(abs(e))),float(np.percentile(abs(e),90))

# Tout à gauche : aucune partie du personnage dans le plan latéral.
rois={'score':(40,135,340,295),'fence':(40,425,340,500),'upper':(40,30,340,110),'mid':(40,310,340,375),'right':(780,100,920,300)}
f=open(sys.argv[2],'w');f.write('pair\tdiff\t'+ '\t'.join(k+'_'+s for k in rois for s in ('dx','dy','mae','p90'))+'\n')
for i in range(len(frames)-1):
 a=blur(frames[i]);b=blur(frames[i+1]);diff=float(abs(frames[i]-frames[i+1]).mean());out=[];guess=None
 for key,roi in rois.items():
  d,mae,p90=translate(a,b,roi,guess if key=='fence' else None,2 if key=='fence' else 10)
  if key=='score':guess=d
  out.extend((*d,mae,p90))
 f.write(str(i)+'\t'+str(diff)+'\t'+'\t'.join(f'{x:.6f}' for x in out)+'\n');f.flush()
f.close()
