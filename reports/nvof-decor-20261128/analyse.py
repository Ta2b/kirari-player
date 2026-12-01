import numpy as np
from pathlib import Path
N=60*34
maps={}
for v in ('before','after'):
 kinds=[];conf=[]
 for p in sorted(Path('/tmp/nia-decor/maps-'+v).glob('*.bin')):
  d=p.read_bytes();kinds.append(np.frombuffer(d[:N],np.uint8).reshape(34,60));conf.append(np.frombuffer(d[2*N:],np.float32).reshape(34,60))
 maps[v]=(np.array(kinds),np.array(conf))
for name,region in [('all',np.s_[:,:,:]),('fence',np.s_[:,4:16,32:56])]:
 print(name)
 for v,(k,c) in maps.items():
  k=k[region];c=c[region]
  print(v,'classes',np.bincount(k.ravel(),minlength=4).tolist(),'safe-bg',int(((k==1)&(c>=.5)).sum()),'of',k.size)
 a,ac=maps['before'];b,bc=maps['after'];a=a[region];b=b[region];ac=ac[region];bc=bc[region]
 print('changed class',int((a!=b).sum()),'new-safe-bg',int(((b==1)&(bc>=.5)&~((a==1)&(ac>=.5))).sum()))
