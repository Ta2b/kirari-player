"""Reproduction CPU du digest final held rouge avec frontière FP16 RGB omise."""
import hashlib
import numpy as np
import final_fixture as f


if __name__=='__main__':
    w,h=22,18;s,p,r,z,ref,_=f.fixture(w,h,True,False,'conf','held')
    _,dims,_,_,_=f.layout(w,h,True,False,'conf');imgs,_,levels=f.prepare_packs(w,h,True,'held',s,dims,r)
    candidate=ref.copy();o=int(s[32]);a=candidate[o:o+6*25*(h//2)*(w//2)].view('<f2').reshape(6,25,h//2,w//2)
    center=levels[3][2][:3].astype(np.float32)
    for k,frame in enumerate(f.frame_ids):a[k,6:9]=np.abs(f.filtered_half(imgs[frame])-center).astype('<f2')
    sha=hashlib.sha256(candidate.tobytes()).hexdigest();bad=int(np.count_nonzero(candidate!=ref))
    print('unrounded RGB confidence diff',bad,sha)
    assert bad==1728 and sha=='5b4b7fa6aed1cbef6917800ee8a328a81491c5237cdd37dfb67911f968b7bab4'
