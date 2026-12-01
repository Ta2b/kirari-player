"""Intersection conservatrice du masque secondaire planifié avec son témoin précédent transporté."""
import importlib.util
from pathlib import Path
import numpy as np
root=Path('/tmp/nia-decor/masque-fin')
w,h=960,540
y,x=np.mgrid[.5:h:2,.5:w:2]
rois={'full':np.ones(x.shape,bool),'left':(x>=320)&(x<415)&(y>=400)&(y<510),
      'right':(x>=640)&(x<720)&(y>=400)&(y<510),'fence':(x>=40)&(x<360)&(y>=425)&(y<500)}
def coords(row,x,y):
 c=[row[f'm{k}'] for k in range(6)];s=.5*max(w,h)
 a,b,d,e=1+c[1]/s,c[2]/s,c[4]/s,1+c[5]/s;ox=c[0]-(c[1]*w+c[2]*h)*.5/s;oy=c[3]-(c[4]*w+c[5]*h)*.5/s
 return (e*(x-ox)-b*(y-oy))/(a*e-b*d),(-d*(x-ox)+a*(y-oy))/(a*e-b*d)
def gate(m,side,x,y):
 xx=np.clip(x/side-.5,0,m.shape[1]-1);yy=np.clip(y/side-.5,0,m.shape[0]-1);i,j=xx.astype(int),yy.astype(int);ii,jj=np.minimum(i+1,m.shape[1]-1),np.minimum(j+1,m.shape[0]-1);fx,fy=xx-i,yy-j
 return np.clip(2*((1-fy)*((1-fx)*m[j,i]+fx*m[j,ii])+fy*((1-fx)*m[jj,i]+fx*m[jj,ii]))-1,0,1)*((x>=0)&(x<w)&(y>=0)&(y<h))
for name,side in [('baseline',16),('hybride8',8)]:
 rows,cols=(h+side-1)//side,(w+side-1)//side
 data=np.genfromtxt(root/name/'ref.tsv',names=True,delimiter='\t');cy,cx=np.meshgrid(np.minimum(h-.5,np.arange(rows)*side+side/2),np.minimum(w-.5,np.arange(cols)*side+side/2),indexing='ij')
 raw=[np.fromfile(root/name/'masks'/f'{i:03}.mask',np.uint8).reshape(5,rows,cols)[2] for i in range(144)]
 for delay in [0,1,2]:
  good=[];s={}
  for i in range(144):
   if i<delay:good.append(np.zeros_like(raw[i]));continue
   m=raw[i].copy();px,py=cx,cy
   for prev in range(i-1,i-1-delay,-1):
    px,py=coords(data[prev],px,py)
    old=gate(raw[prev],side,px,py)>=.5;m&=old
   good.append(m)
   if not 13<=i<120:continue
   now=gate(m,side,x,y)
   old=gate(good[i-1],side,*coords(data[i-1],x,y))
   for roi,r in rois.items():
    s.setdefault(roi+'_cov',[]).append(now[r].mean()*100);s.setdefault(roi+'_flip',[]).append(abs(now[r]-old[r]).mean()*100)
  print(name,delay,' '.join(f'{k}={np.median(v):.2f}' for k,v in s.items()))
