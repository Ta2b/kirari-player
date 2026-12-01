#!/usr/bin/env python3
"""Independent NumPy FP32 pool with one FP16 RNE store; tiny stress and authenticated real RGB."""

import json
from pathlib import Path
import numpy as np
from probe import HERE, ROOT, sha

OUT=HERE/'fixtures'

def pool(rgb):
    a=rgb.astype(np.float32)
    # Explicit left-to-right sums, matching CUDA mathematical contract but independent code.
    p=a[:,0::2,0::2]+a[:,0::2,1::2]
    p=p+a[:,1::2,0::2]
    p=p+a[:,1::2,1::2]
    return (p*np.float32(.25)).astype('<f2')

def main():
    assert not OUT.exists();OUT.mkdir()
    tiny=OUT/'odd-input.f16';rng=np.random.default_rng(20261130)
    codes=rng.integers(0,0x3c01,size=(3,34,62),dtype=np.uint16)
    # Finite signs, subnormals, midpoints, zeros and borders (odd static stress is outside product TFix valid shape).
    codes.flat[::13] ^= np.uint16(0x8000)
    codes.flat[:12]=np.array([0,1,2,3,0x03ff,0x0400,0x3c00,0x3bff,0x8000,0x8001,0x3555,0x3556],dtype=np.uint16)
    codes.tofile(tiny)
    real=ROOT/'build/chantier-nvidia/lot0-span-release-abba/input.f16'
    assert sha(real)=='8c8b55645d1aec50a10d960b8f278f20fe2bfbbdf3ffc3eeef58cca7c41d137f'
    results={}
    for name,p,h,w in [('odd',tiny,17,31),('real',real,540,960)]:
        src=np.fromfile(p,dtype='<f2').reshape(3,2*h,2*w);assert np.isfinite(src).all()
        out=pool(src);assert out.shape==(3,h,w) and np.isfinite(out).all()
        reference=OUT/(name+'-oracle.f16');out.tofile(reference)
        results[name]={'input':str(p),'input_sha256':sha(p),'oracle':str(reference),'oracle_sha256':sha(reference),
                      'shape':[3,h,w],'elements':out.size,'subnormals_input':int(((src.view('<u2')&0x7fff)>0).sum()-((src.view('<u2')&0x7fff)>=0x400).sum()),
                      'glsl_eligible':h%2==0 and w%2==0}
    (OUT/'receipt.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))

if __name__=='__main__':main()
