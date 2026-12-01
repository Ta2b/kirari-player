#!/usr/bin/env python3
"""Préparer la capture ORT originale; pas de whole infer sans --execute explicite (CPU seulement)."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort

from prepare import HERE,ROOT,SOURCE,SOURCE_SHA,FLOW_SHAPE,P_SHAPE,STOCK_F,STOCK_P,STOCK_OUT,sha,need

M3=ROOT/'build/chantier-nvidia/lot3-gmflow-m3.AEiSBV/cpu';MANIFEST_SHA='19fdc9fb95e4ad4717451e7919c8e2ceee94185f1c9521261be2aab3cc14d48a'
OLD_REF=Path('/dev/shm/kirari-gmflow-upsample-oracle-real-ab-v1')
TAPS={STOCK_F:('fine-flow.f32',FLOW_SHAPE),STOCK_P:('local-probabilities.f32',P_SHAPE),STOCK_OUT:('pre-flow.f32',FLOW_SHAPE)}
sys.path.insert(0,str(ROOT/'tools/bench/qualite'))
from fp32 import promote


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=('real-ab','mire-translation'),default='real-ab')
    p.add_argument('--execute',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    need(bool(a.out)==a.execute,'whole ORT CPU seulement après demande explicite')
    need(sha(SOURCE)==SOURCE_SHA and sha(M3/'manifest.json')==MANIFEST_SHA,'source/manifest changé')
    m=json.loads((M3/'manifest.json').read_text());r=m['cases'][a.case];inp=M3/a.case/'input.f16';need(sha(inp)==r['input_sha256'],'entrée changée')
    need(ort.__version__==m['ort_version']=='1.31.0','utiliser ORT archivage 1.31.0')
    for name,v in r['outputs'].items():need(sha(M3/a.case/v['file'])==v['sha256'],'oracle archivé changé '+name)
    print('CPU preflight capture PASS ; aucune whole inference encore',flush=True)
    if not a.execute:return
    d=a.out.resolve();need(d.parent==Path('/dev/shm') and d.name.startswith('kirari-gmflow-propagation-oracle-') and not d.exists(),'scratch hôte neuf requis')
    model=promote(onnx.load(SOURCE));original=tuple(v.name for v in model.graph.output)
    need(set(original)==set(r['outputs']),'sorties du modèle différentes du manifest')
    for name,(_,shape) in TAPS.items():model.graph.output.append(helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,shape))
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1;opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False
    s=ort.InferenceSession(model.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    x=np.fromfile(inp,'<f2').reshape(1,6,1152,1920).astype(np.float32);names=(*original,*TAPS)
    outs=dict(zip(names,s.run(list(names),{'frames':x}),strict=True));d.mkdir();checks={}
    for n in original:
        v=r['outputs'][n];want=np.fromfile(M3/a.case/v['file'],'<f4').reshape(v['shape']);got=outs[n]
        checks[n]={'bit_identical':bool(np.array_equal(got,want)),'max_abs':float(np.max(np.abs(got-want)))}
    proof={'case':a.case,'scope':'original stock model FP32 exact archived provider; marked three taps','source_sha256':SOURCE_SHA,
           'manifest_sha256':MANIFEST_SHA,'input_sha256':r['input_sha256'],'ort':ort.__version__,'checks':checks,'taps':{}}
    if all(q['bit_identical'] for q in checks.values()):
        for n,(name,shape) in TAPS.items():
            got=outs[n];need(got.shape==shape and got.dtype==np.float32 and np.isfinite(got).all(),'tap oracle non conforme')
            got.astype('<f4',copy=False).tofile(d/name);proof['taps'][name]=sha(d/name)
        if a.case=='real-ab':
            old=json.loads((OLD_REF/'reference.json').read_text());need(proof['taps']['pre-flow.f32']==old['taps']['pre-flow.f32'],'ancien préflot oracle différent')
    (d/'reference.json').write_text(json.dumps(proof,indent=2)+'\n')
    need(len(proof['taps'])==3,'oracle marqué différent; stop')


if __name__=='__main__':main()
