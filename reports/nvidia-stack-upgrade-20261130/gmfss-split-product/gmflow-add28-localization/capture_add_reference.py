#!/usr/bin/env python3
"""Unique future ORT1.31 CPU oracle; no inference without --execute."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort

from prepare_add import HERE,PREV,ROOT,ORACLE,COARSE,RESIDUAL,STOCK_F,STOCK_P,STOCK_OUT,FLOW_SHAPE,P_SHAPE,SOURCE,SOURCE_SHA,sha,need
from capture_reference import M3,MANIFEST_SHA,promote

OLD_REF=Path('/dev/shm/kirari-gmflow-propagation-oracle-real-ab-v1')
TAPS={COARSE:('coarse-flow.f32',FLOW_SHAPE),RESIDUAL:('local-residual.f32',FLOW_SHAPE),STOCK_F:('fine-flow.f32',FLOW_SHAPE),
      STOCK_P:('local-probabilities.f32',P_SHAPE),STOCK_OUT:('pre-flow.f32',FLOW_SHAPE)}


def preflight():
    need(sha(SOURCE)==SOURCE_SHA and sha(M3/'manifest.json')==MANIFEST_SHA,'source/manifest modifié')
    m=json.loads((M3/'manifest.json').read_text());r=m['cases']['real-ab'];inp=M3/'real-ab'/'input.f16'
    need(ort.__version__==m['ort_version']=='1.31.0' and sha(inp)==r['input_sha256'],'oracle/input différent')
    for n,v in r['outputs'].items():need(sha(M3/'real-ab'/v['file'])==v['sha256'],'oracle M3 changé '+n)
    prior=json.loads((OLD_REF/'reference.json').read_text());need(len(prior['checks'])==9 and all(x['bit_identical'] for x in prior['checks'].values()),'oracle F/P/O ancien non exact')
    for name,digest in prior['taps'].items():need(sha(OLD_REF/name)==digest,'tap antérieur différent')
    return r,inp,prior


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');a=p.parse_args();r,inp,prior=preflight()
    print('CPU preflight Add28 oracle PASS, aucune whole inference encore',flush=True)
    if not a.execute:return
    need(not ORACLE.exists(),'sortie oracle déjà existante, aucun reroll')
    tmp=ORACLE.parent/(ORACLE.name+'-tmp');need(not tmp.exists(),'tmp oracle déjà existant');tmp.mkdir();os.environ['TMPDIR']=str(tmp)
    m=promote(onnx.load(SOURCE));roles=tuple(v.name for v in m.graph.output);need(set(roles)==set(r['outputs']),'sorties originales inattendues')
    for n,(_,shape) in TAPS.items():m.graph.output.append(helper.make_tensor_value_info(n,onnx.TensorProto.FLOAT,shape))
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1;opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False
    s=ort.InferenceSession(m.SerializeToString(),opts,providers=['CPUExecutionProvider']);x=np.fromfile(inp,'<f2').reshape(1,6,1152,1920).astype('f4')
    names=(*roles,*TAPS);v=dict(zip(names,s.run(list(names),{'frames':x}),strict=True));ORACLE.mkdir();checks={}
    for n in roles:
        k=r['outputs'][n];x=np.fromfile(M3/'real-ab'/k['file'],'<f4').reshape(k['shape']);checks[n]={'bit_identical':bool(np.array_equal(v[n],x)),'max_abs':float(np.max(np.abs(v[n]-x)))}
    proof={'scope':'unique Add28 original promotion ORT1.31, real-ab','case':'real-ab','source_sha256':SOURCE_SHA,'manifest_sha256':MANIFEST_SHA,
           'input_sha256':r['input_sha256'],'ort':ort.__version__,'checks':checks,'taps':{},'prior_reference_sha256':sha(OLD_REF/'reference.json')}
    if all(z['bit_identical'] for z in checks.values()):
        for n,(name,shape) in TAPS.items():
            z=v[n];need(z.dtype==np.float32 and z.shape==shape and np.isfinite(z).all(),'tap invalide '+n);z.astype('<f4',copy=False).tofile(ORACLE/name);proof['taps'][name]=sha(ORACLE/name)
        need(all(proof['taps'][n]==d for n,d in prior['taps'].items()),'ancien F/P/O oracle changé')
        proof['add_fp32_bit_exact']=bool(np.array_equal(v[COARSE]+v[RESIDUAL],v[STOCK_F]));need(proof['add_fp32_bit_exact'],'Add28 oracle non reproduit')
    (ORACLE/'reference.json').write_text(json.dumps(proof,indent=2)+'\n');need(len(proof['taps'])==5,'oracle marqué non fidèle')


if __name__=='__main__':main()
