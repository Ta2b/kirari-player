"""CPU arithmetic proof: F32 half-resize from the exact (already F16) pair frame."""
import os,sys
from pathlib import Path
import numpy as np
import probe as p

out=Path(sys.argv[1]).resolve();p.check(out.parent==p.HERE and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU private')
manifest,_=p.preflight();results={}
for name in p.CASES:
    case=p.CPU/name;x=np.fromfile(case/'input.f16','<f2').reshape(p.m3.SHAPE).astype(np.float32)
    # gmfss_pair_flow_glue.cu::half_sample uses warp::lerp2(...,.5,.5).
    reduced=(x[:,:,::2,::2]*.5+x[:,:,::2,1::2]*.5)*.5+(x[:,:,1::2,::2]*.5+x[:,:,1::2,1::2]*.5)*.5
    results[name]={}
    for side in (0,1):
        role=f'half{side}';v=np.ascontiguousarray(reduced[:,3*side:3*(side+1)])
        oracle=manifest['cases'][name]['outputs'][role]
        ref=np.fromfile(case/oracle['file'],'<f4').reshape(p.m3.OUTPUTS[role]);p.check(np.array_equal(v.view('<u4'),ref.view('<u4')),'half FP32 source mismatch')
        results[name][role]={'bits_equal':v.size,'oracle_sha':oracle['sha256'],'source_reconstructed_sha':p.mask.arr_sha(v)}
p.dump(out/'source-half32-proof.json',{'complete':True,'scope':'pure FP32 arithmetic from original padded F16 input, 6/6 exact half outputs; CUDA implementation itself not run','results':results})
