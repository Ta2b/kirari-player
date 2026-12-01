"""Reproduction CPU de la sortie GPU X2 rouge par omission de la frontière F16 du flot."""
import hashlib
from pathlib import Path

import numpy as np
import blocks_fixture as b
from diagnose_blocks_hash import resize


if __name__=='__main__':
    F=np.float32;w,h=22,18;s,p,z,reference,_=b.fixture(w,h,True,False,2)
    pw,ph,lw,lh=map(int,(s[11],s[14],s[12],s[15]));yw,yh=map(int,(s[17],s[20]))
    x1=z[int(s[5]):int(s[5])+6*26*pw*ph].view('<f2').reshape(6,26,ph,pw)
    y1=z[int(s[8]):int(s[8])+6*11*yw*yh].view('<f2').reshape(6,11,yh,yw).astype(F)
    prior=resize(y1,ph,pw,F(yw)/F(pw),F(yh)/F(ph));prior[:,:2]+=x1[:,24:26].astype(F)
    data=resize(prior,lh,lw,F(pw)/F(lw),F(ph)/F(lh));unrounded=F(2)*data[:,:2]
    candidate=reference.copy();off=int(s[6]);x=candidate[off:off+6*26*lh*lw].view('<f2').reshape(6,26,lh,lw)
    for k,frame in enumerate(b.frame_ids):
        moved,_=b.warp(b.pyramid(frame,2,lw,lh),unrounded[k]);x[k,3:6]=moved[:3];x[k,10:14]=moved[3:]
    actual=np.fromfile(Path(__file__).resolve().parent/'gpu-blocks-x2-attribution-v1/actual.f16',dtype='<u2')
    digest=hashlib.sha256(candidate.tobytes()).hexdigest()
    print('warp unrounded F32',np.count_nonzero(candidate!=reference),digest,'GPU residual',np.count_nonzero(candidate!=actual))
    assert np.count_nonzero(candidate!=reference)==233 and np.array_equal(candidate,actual)
