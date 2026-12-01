#!/usr/bin/env python3
"""CPU petit : peut-on garder l'interface préflot stock FP16 sans perdre la garde ?"""
import json
from pathlib import Path

import numpy as np

from analyze import HERE,ROOT,UP,M3,AUDIT,FINAL,FINAL_SHAPE,MANIFEST_SHA,STOCK_LOGITS,LOGIT_SHAPE,FLOW_SHAPE,sha,need,load,q,session,metrics,eligible,margins


def main():
    ref=Path('/dev/shm/kirari-gmflow-upsample-oracle-real-ab-v1');stock=ROOT/'build/chantier-nvidia/gmflow-indexed-replay-20261130-v1/real-ab'
    previous=json.loads((UP/'attribution-real-ab-v1.json').read_text());need(previous['stock_all_bindings_identical'],'attribution précédente non exacte')
    r=json.loads((ref/'reference.json').read_text());need(sha(ref/'pre-flow.f32')==r['taps']['pre-flow.f32'] and all(x['bit_identical'] for x in r['checks'].values()),'préflot oracle changé')
    need(sha(stock/'logits.f16')==previous['indexed_callbacks'][STOCK_LOGITS]['shared_sha256'],'logits stock changés')
    need(sha(M3/'manifest.json')==MANIFEST_SHA,'manifest différent');m=json.loads((M3/'manifest.json').read_text())['cases']['real-ab'];base=json.loads((AUDIT/'real-ab/metrics.json').read_text())
    f=load(ref/'pre-flow.f32','<f4',FLOW_SHAPE);l=load(stock/'logits.f16','<f2',LOGIT_SHAPE);w=[]
    for n in FINAL:
        v=m['outputs'][n];p=M3/'real-ab'/v['file'];need(sha(p)==v['sha256'],'oracle changé');w.append(load(p,'<f4',FINAL_SHAPE))
    v=m['outputs']['/metricnet/Concat_30_output_0'];p=M3/'real-ab'/v['file'];need(sha(p)==v['sha256'],'oracle mask changé');mask=load(p,'<f4',tuple(v['shape']))[0,12:14].astype(bool)
    c=UP/'upsample-cut-fp32.onnx';need(sha(c)==json.loads((UP/'cut-receipt.json').read_text())['cut_sha256'],'coupe aval changée');s=session(str(c));out={}
    for label,pre in [('oracle_f32',f),('oracle_rounded_fp16',q(f))]:
        y=s.run(None,{'__m3_precision__2062':pre,'__m3_precision__2074':l});sc={n:metrics(a,b,n) for n,a,b in zip(FINAL,y,w,strict=True)}
        _,ms=margins(y[0][0],y[1][0]);flips=[int(np.count_nonzero(a!=b)) for a,b in zip(ms,mask,strict=True)]
        out[label]={'flow_metrics':sc,'mask_flips':flips,'preflow_quant_max_abs':float(np.max(np.abs(pre-f))),
                    'admitted':all(eligible(sc[n],base[n],n) for n in FINAL) and max(flips)<=17}
    need(all(x['admitted'] for x in out.values()),'frontière half insuffisante')
    p=HERE/'boundary-receipt-real-ab.json';need(not p.exists(),'preuve déjà existante');p.write_text(json.dumps({'scope':'CPU existing exact taps, no whole inference or GPU','previous_receipt_sha256':sha(UP/'attribution-real-ab-v1.json'),
       'oracle_preflow_sha256':sha(ref/'pre-flow.f32'),'stock_logits_sha256':sha(stock/'logits.f16'),'combos':out},indent=2)+'\n');print('FP16 boundary PASS (real-ab)')


if __name__=='__main__':main()
