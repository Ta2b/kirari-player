"""Préfaisabilité CPU : capture + oracle FP32 indépendants et interprète Triton."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import triton
import onnxruntime as ort

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
assert os.environ.get('TRITON_INTERPRET') == '1'
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT=Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
SCRIPT=ROOT/'tools/bench/kernel_portable/triton_tfix'
sys.path.insert(0,str(SCRIPT))
from bench_head import SHAPE, TILES, capture, digest, metric
from head_oracle import CENTER, check_shared, load_model, ort_fp32, pad_input, prepare, cpu_staged
from head import fused_head

OUT=Path(__file__).parent
LAYOUT=ROOT/'build/chantier-nvidia/tfix-conf-layout-20261129'
PROFILE=ROOT/'build/chantier-nvidia/lot2-drba-reprise-20261128/profil/.cache/kirari'
MODEL=PROFILE/'modeles/temporalfix_s1_v1.1_op18_fp16-fusion1-window-half-540x960-90deed0d4b672c91-conf.onnx'
OLD_PLAN=PROFILE/'engines/aji-v3-fca226eef13900eb79d197281067dc6e907ce371027ddbbcd37c96cc733ccd54.engine'
PLANS={'production-113':OLD_PLAN,'chw-115':LAYOUT/'chw-115/model.plan','hwc8-115':LAYOUT/'hwc8-115/model.plan'}
CAPTURES={'first002':Path('/tmp/kirari-tfix-s1-b2-conf-first2-20261129/conf-first002.input.f16'),
          'first013':Path('/tmp/kirari-tfix-s1-conf-first13-20261129/conf-first013.input.f16')}


def main():
    manifest=json.loads((LAYOUT/'plans.sha256.json').read_text())
    plan_sha={k:digest(p) for k,p in PLANS.items()}
    assert manifest==plan_sha
    model_sha=digest(MODEL)
    assert model_sha=='192380f2f94c515aa94b4f2e1c4b9e52ae464a3eb3cf7e39196a5c175bc70fc8'
    m,w,b,a=load_model(MODEL)
    prepared=prepare(w,b)
    tensors=list(map(torch.from_numpy,prepared))
    receipt={'env':{'triton':triton.__version__,'torch':torch.__version__,'ort':ort.__version__,
                     'provider':'CPUExecutionProvider','interpreter':'CPU'},
             'model_sha':model_sha,'plan_sha':plan_sha,
             'capture':{}, 'crops':{},'prior_hwc8_decision':json.loads((LAYOUT/'decision.json').read_text())}
    def checkpoint():
        (OUT/'cpu-preflight.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    cases={}
    for label,path in CAPTURES.items():
        x=capture(path,model_sha)
        equal=[c for c in range(25) if all(np.array_equal(x[k,c].view(np.uint16), x[0,c].view(np.uint16)) for k in range(1,6))]
        assert set(CENTER)<=set(equal)
        ref=ort_fp32(m,x)
        assert ref.dtype==np.float32 and ref.shape==(6,1,*SHAPE[2:]) and np.isfinite(ref).all()
        receipt['capture'][label]={'path':str(path),'sha256':digest(path),'shape':list(x.shape),'bit_equal_channels':equal,
                                  'input_min':float(x.min()),'input_max':float(x.max()),'oracle_min':float(ref.min()),'oracle_max':float(ref.max())}
        print('oracle full',label, 'equal channels',equal,'range',ref.min(),ref.max(),flush=True)
        crop=np.array(x[...,13:32,21:68],copy=True)
        assert check_shared(crop)
        altered=crop.copy(); altered[5,CENTER[-1],0,0]=np.float16(3)
        if np.array_equal(altered[5,CENTER[-1],0,0],crop[5,CENTER[-1],0,0]):
            altered[5,CENTER[-1],0,0]=np.float16(-3)
        assert not check_shared(altered)
        cases[label+'-crop']=crop
        checkpoint()
    rng=np.random.default_rng(29011)
    signed=(rng.standard_normal((6,25,19,47))*.2).astype(np.float16)
    signed[:,CENTER]=signed[0,CENTER]
    cases['synthetic']=signed
    for label,x in cases.items():
        h,wx=x.shape[2:]
        ref=ort_fp32(m,x)
        staged=cpu_staged(x,w,b,a)
        source=torch.from_numpy(pad_input(x))
        receipt['crops'][label]={'oracle_shape':list(ref.shape),'oracle_dtype':str(ref.dtype),
                                  'staged_fp16':metric(staged,ref),'triton':{}}
        for tx,ty,m1,m2,mo,warps in TILES:
            for share in (False,True):
                actual=torch.full((6,h,wx,8),float('nan'),dtype=torch.float16)
                grid=(triton.cdiv(wx,tx),triton.cdiv(h,ty),1 if share else 6)
                variant=f'{tx}x{ty}-'+('share' if share else 'full')
                fused_head[grid](source,*tensors,actual,h,wx,tx,ty,m1,m2,mo,share,a,num_warps=warps,num_stages=1)
                result=actual.numpy()
                assert np.isfinite(result).all() and np.all(result[...,1:]==0)
                logical=result[...,0][:,None]
                row=metric(logical,ref)
                row['max_difference_vs_staged']=float(np.max(np.abs(logical.astype(np.float32)-staged.astype(np.float32))))
                receipt['crops'][label]['triton'][variant]=row
                print(label,variant,'CPU metric',row['admis'],'max staged delta',row['max_difference_vs_staged'],flush=True)
                checkpoint()


if __name__=='__main__':
    main()
