#!/usr/bin/env python3
"""CPU-only teacher-forced attribution. Exact stock binding identity required before interpreting."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

from capture_reference import M3, MANIFEST_SHA, SOURCE_SHA, FINAL, sha
from prepare_cut import HERE, ROOT, FLOW, LOGITS, FLOW_SHAPE, LOGIT_SHAPE, OUT_SHAPE
from indexed_callbacks import verify_case_receipt
from replay_indexed import PLAN_SHA, RECEIPT, WORK, original as stock_capture

sys.path.insert(0,str(ROOT/'tools/bench/span_native'))
from gmflow_m3 import OUTPUTS, raw_filename, metrics, eligible
from gmflow_mask_probe import margins

AUDIT=HERE.parent/'gmflow-fullcold-audit-v2'


def require(v,msg):
    if not v:raise RuntimeError(msg)


def load(path,dtype,shape):
    z=np.fromfile(path,dtype).reshape(shape)
    require(np.isfinite(z).all(),f'nonfinite {path}')
    return z.astype(np.float32)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=('real-ab','mire-translation'),required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--stock',type=Path,required=True,help='instrumented run raw bindings + pre-flow.f16/logits.f16')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();require(not a.out.exists(),'reçu existant')
    require(a.stock.resolve()==(WORK/a.case).resolve(),'seul le nouveau replay indexé est admissible')
    callback_proof=verify_case_receipt(a.stock,a.case,stock_capture.TAPS,json.loads(RECEIPT.read_text()),PLAN_SHA)
    manifest=json.loads((M3/'manifest.json').read_text());m=manifest['cases'][a.case]
    reference=json.loads((a.reference/'reference.json').read_text())
    require(sha(M3/'manifest.json')==MANIFEST_SHA==reference['manifest_sha256'] and
            reference['case']==a.case and reference['source_sha256']==SOURCE_SHA and
            reference['input_sha256']==m['input_sha256'] and
            all(v['bit_identical'] for v in reference['checks'].values()),'oracle CPU non identique')
    baseline=json.loads((AUDIT/a.case/'metrics.json').read_text())
    original={name:a.stock/raw_filename(name,'output',shape) for name,shape in OUTPUTS.items()}
    check={name:{'captured_sha256':sha(path),'expected_sha256':baseline[name]['sha256_raw']} for name,path in original.items()}
    input_raw=a.stock/raw_filename('frames','input',(1,6,1152,1920))
    input_same=sha(input_raw)==m['input_sha256']
    identical=input_same and all(v['captured_sha256']==v['expected_sha256'] for v in check.values())
    report={'scope':'exact stock 11.5 binding identity required; teacher forced CPU not a new model',
            'case':a.case,'source_sha256':SOURCE_SHA,'stock_identity':check,'input_identical':input_same,
            'stock_all_bindings_identical':identical,'indexed_callbacks':callback_proof}
    if not identical:
        report['stop']='instrumentation a changé la sortie : aucune attribution au plan stock'
        a.out.write_text(json.dumps(report,indent=2)+'\n');return 3
    for name in ('pre-flow.f32','logits.f32'):
        require(sha(a.reference/name)==reference['taps'][name],'taps oracle modifiés')
    of=load(a.reference/'pre-flow.f32','<f4',FLOW_SHAPE);ol=load(a.reference/'logits.f32','<f4',LOGIT_SHAPE)
    gf=load(a.stock/'pre-flow.f16','<f2',FLOW_SHAPE);gl=load(a.stock/'logits.f16','<f2',LOGIT_SHAPE)
    wants=[]
    for n in FINAL:
        r=m['outputs'][n];path=M3/a.case/r['file'];require(sha(path)==r['sha256'],'oracle flow modifié')
        wants.append(load(path,'<f4',OUT_SHAPE))
    role='/metricnet/Concat_30_output_0';r=m['outputs'][role];path=M3/a.case/r['file']
    require(sha(path)==r['sha256'],'oracle masque modifié')
    masks=load(path,'<f4',tuple(r['shape']))[0,12:14].astype(bool)
    actual=[load(original[n],'<f2',OUT_SHAPE) for n in FINAL]
    cut=HERE/'upsample-cut-fp32.onnx';receipt=json.loads((HERE/'cut-receipt.json').read_text())
    require(sha(cut)==receipt['cut_sha256'],'coupe modifiée')
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s=ort.InferenceSession(str(cut),opts,providers=['CPUExecutionProvider'])
    def score(pair):
        scores={n:metrics(x,y,n) for n,x,y in zip(FINAL,pair,wants,strict=True)}
        _,mask=margins(pair[0][0],pair[1][0])
        flips=[int(np.count_nonzero(x!=y)) for x,y in zip(mask,masks,strict=True)]
        # Binary threshold 45 dB on 552960 pixels allows <=17 flips; other MetricNet channels not evaluated.
        ok=all(eligible(scores[n],baseline[n],n) for n in FINAL) and max(flips)<=17
        return {'flow_metrics':scores,'mask_flips':flips,'flow_and_mask_subset_admitted':ok}
    results={}
    for name,f,l in [('oracle-oracle',of,ol),('stock-flow-oracle-logits',gf,ol),
                     ('oracle-flow-stock-logits',of,gl),('stock-stock',gf,gl)]:
        y=s.run(None,{FLOW:f,LOGITS:l});results[name]=score(y)
        if name=='oracle-oracle':
            # Independent cut must reproduce the reference well enough to be an attribution witness;
            # no alternative oracle nor reclassification of original model is allowed.
            exact=all(np.array_equal(x,w) for x,w in zip(y,wants,strict=True))
            results[name]['bit_identical_to_archived']=exact
            if not exact:
                report['stop']='coupe FP32 ne reproduit pas octet pour octet les flots oracle';report['combos']=results
                a.out.write_text(json.dumps(report,indent=2)+'\n');return 3
    # Use actual stock mask bindings (not recomputed after FP16 rounded flow) for the true measured route.
    results['actual_stock']=score(actual)
    actualmask=load(original[role],'<f2',tuple(r['shape']))[0,12:14].astype(bool)
    results['actual_stock']['mask_flips_binding']=[int(np.count_nonzero(x!=y)) for x,y in zip(actualmask,masks,strict=True)]
    results['actual_stock']['flow_and_mask_binding_admitted']=all(
        eligible(results['actual_stock']['flow_metrics'][n],baseline[n],n) for n in FINAL
    ) and max(results['actual_stock']['mask_flips_binding'])<=17
    report['combos']=results
    report['stop_low_cost_head']=not results['stock-flow-oracle-logits']['flow_and_mask_subset_admitted']
    report['interpretation']='Fail ideal logits with stock preflow -> head-only cannot qualify faithful path; stop. If stock-stock FP32 tail passes subset, tail precision is candidate, never promotion.'
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return 0

if __name__=='__main__':raise SystemExit(main())
