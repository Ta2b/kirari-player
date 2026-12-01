#!/usr/bin/env python3
"""Future CPU capture of the two FP32 M3 oracle taps; no GPU. Requires free memory deliberately."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort

from prepare_cut import ROOT, FLOW_SHAPE, LOGIT_SHAPE

SOURCE=Path('/tmp/kirari-gmfss-conv-cache-20261129/profil/.cache/kirari/modeles/'
            'gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62-natif1-576x960-3a97c5c7739732c7-flow.onnx')
SOURCE_SHA='d69a40b565a3bf7041523f045ddc6b53cac724228a68b51211b4a4e2104cef6a'
M3=ROOT/'build/chantier-nvidia/lot3-gmflow-m3.AEiSBV/cpu'
MANIFEST_SHA='19fdc9fb95e4ad4717451e7919c8e2ceee94185f1c9521261be2aab3cc14d48a'
STOCK_FLOW='/flownet/feature_flow_attn_1/Transpose_6_output_0'
STOCK_LOGITS='/flownet/upsampler/upsampler.2/Conv_output_0'
FINAL=('/Div_1_output_0','/Div_2_output_0')
sys.path.insert(0,str(ROOT/'tools/bench/qualite'))
from fp32 import promote


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=('real-ab','mire-translation'),required=True)
    p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();d=a.out.resolve()
    assert d.parent==Path('/dev/shm') and d.name.startswith('kirari-gmflow-upsample-oracle-') and not d.exists()
    assert sha(a.source)==SOURCE_SHA and sha(M3/'manifest.json')==MANIFEST_SHA
    manifest=json.loads((M3/'manifest.json').read_text());record=manifest['cases'][a.case]
    assert ort.__version__==manifest['ort_version']=='1.31.0'
    inp=M3/a.case/'input.f16';assert sha(inp)==record['input_sha256']
    m=promote(onnx.load(a.source))
    for name,shape in ((STOCK_FLOW,FLOW_SHAPE),(STOCK_LOGITS,LOGIT_SHAPE)):
        m.graph.output.append(helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,shape))
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False
    s=ort.InferenceSession(m.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    x=np.fromfile(inp,np.float16).reshape(1,6,1152,1920).astype(np.float32)
    flow,logits,*final=s.run([STOCK_FLOW,STOCK_LOGITS,*FINAL],{'frames':x})
    d.mkdir();checks={}
    for name,got in zip(FINAL,final,strict=True):
        r=record['outputs'][name];refpath=M3/a.case/r['file'];assert sha(refpath)==r['sha256']
        ref=np.fromfile(refpath,np.float32).reshape(r['shape']);e=got.astype(np.float64)-ref
        checks[name]={'bit_identical':bool(np.array_equal(got,ref)),'max_abs':float(np.max(np.abs(e)))}
    # Refuse attribution if marking CPU output changed the original archived flow oracle.
    proof={'scope':'CPU original FP16 graph exactly promoted, taps, ORT archived recipe',
           'case':a.case,'source_sha256':SOURCE_SHA,'input_sha256':record['input_sha256'],
           'manifest_sha256':MANIFEST_SHA,'ort':ort.__version__,'checks':checks,'taps':{}}
    if all(x['bit_identical'] for x in checks.values()):
        for a,name,shape in ((flow,'pre-flow.f32',FLOW_SHAPE),(logits,'logits.f32',LOGIT_SHAPE)):
            assert a.shape==shape and a.dtype==np.float32 and np.isfinite(a).all()
            a.astype('<f4',copy=False).tofile(d/name);proof['taps'][name]=sha(d/name)
    (d/'reference.json').write_text(json.dumps(proof,indent=2)+'\n')
    assert len(proof['taps'])==2,'oracle marqué différent ; arrêt'

if __name__=='__main__':main()
