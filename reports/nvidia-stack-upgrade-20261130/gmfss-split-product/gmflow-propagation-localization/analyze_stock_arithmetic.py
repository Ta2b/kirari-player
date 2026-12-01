#!/usr/bin/env python3
"""Expérience distincte : même GEMV stock exact, toutes entrées/outputs Half, seuil M3 inchangé."""
import json
from pathlib import Path

import numpy as np

from prepare import B,H,W,FLOW_SHAPE,P_SHAPE,STOCK_F,STOCK_P,STOCK_OUT,sha,need,session
from analyze import HERE,ROOT,UP,M3,MANIFEST_SHA,AUDIT,STOCK_PLAN_SHA,STOCK_LOGITS,LOGIT_SHAPE,FINAL,FINAL_SHAPE,TAPS,load,q,metrics,eligible,margins,verify_case_receipt,OUTPUTS,raw_filename

STOCK=Path('/dev/shm/kirari-gmflow-propagation-marked-v1/real-ab');ORACLE=Path('/dev/shm/kirari-gmflow-propagation-oracle-real-ab-v1')
PLAN=STOCK.parent/'marked.engine'


def fixed_prop(f,p):
    """Un même ordre mathématique pour chaque code : products Half exacts en FP32."""
    f=q(f);p=q(p);need(f.shape==FLOW_SHAPE and p.shape==P_SHAPE,'forme')
    padded=np.pad(f,((0,0),(0,0),(1,1),(1,1)));w=p.reshape(B,H,W,9)
    t=[padded[:,:,dy:dy+H,dx:dx+W]*w[:,:,:,dy*3+dx][:,None] for dy in range(3) for dx in range(3)]
    l0=(t[0]+t[4])+t[8];l1=t[1]+t[5];l2=t[2]+t[6];l3=t[3]+t[7]
    return q((l0+l2)+(l1+l3))


def main():
    out=HERE/'attribution-stock-arithmetic-real-ab-v1.json';need(not out.exists(),'preuve existe, aucun reroll')
    report={'scope':'expérience distincte autorisée: toutes F/P/O Half, modèle stock fixed GEMV; pas de relaxed ORT replay','status':'stopped','case':'real-ab','gpu':False,'combos':{}}
    try:
        prev=json.loads((HERE/'attribution-local-real-ab-v1.json').read_text());diag=json.loads((HERE/'rounding-diagnostic-v1.json').read_text())
        need(prev['status']=='stopped' and not diag['attribution_allowed'] and diag['models']['stock']['strided4_fp32_tree']['different_native_codes']==0,'preuve ordre stock absente')
        cap=json.loads((HERE/'stock-capture-v1.json').read_text());need(cap['stock_plan_sha256']==STOCK_PLAN_SHA and sha(PLAN)==cap['plan_sha256'],'plan marqué distinct')
        cb=verify_case_receipt(STOCK,'real-ab',TAPS,cap,cap['plan_sha256']);need(sha(M3/'manifest.json')==MANIFEST_SHA,'manifest changé')
        archive=json.loads((M3/'manifest.json').read_text())['cases']['real-ab'];base=json.loads((AUDIT/'real-ab/metrics.json').read_text())
        need(sha(STOCK/raw_filename('frames','input',(1,6,1152,1920)))==archive['input_sha256'],'entrée changée')
        for n,shape in OUTPUTS.items():need(sha(STOCK/raw_filename(n,'output',shape))==base[n]['sha256_raw'],'binding changé')
        rp=json.loads((ORACLE/'reference.json').read_text());need(rp['source_sha256']==cap['stock_source_sha256'] and rp['input_sha256']==archive['input_sha256'] and all(x['bit_identical'] for x in rp['checks'].values()),'oracle différent')
        for n,d in rp['taps'].items():need(sha(ORACLE/n)==d,'tap oracle changé')
        sf=load(STOCK/'fine-flow.f16','<f2',FLOW_SHAPE);sp=load(STOCK/'local-probabilities.f16','<f2',P_SHAPE);so=load(STOCK/'pre-flow.f16','<f2',FLOW_SHAPE);sl=load(STOCK/'logits.f16','<f2',LOGIT_SHAPE)
        of=load(ORACLE/'fine-flow.f32','<f4',FLOW_SHAPE);op=load(ORACLE/'local-probabilities.f32','<f4',P_SHAPE);oo=load(ORACLE/'pre-flow.f32','<f4',FLOW_SHAPE)
        stock_o=fixed_prop(sf,sp);need(np.array_equal(stock_o.astype('f2').view('u2'),so.astype('f2').view('u2')),'stock-stock ne reproduit pas chaque code')
        report['stock_stock_exact_codes']=int(stock_o.size);report['rounding_diagnostic_sha256']=sha(HERE/'rounding-diagnostic-v1.json');report['previous_stopped_receipt_sha256']=sha(HERE/'attribution-local-real-ab-v1.json')
        cut=UP/'upsample-cut-fp32.onnx';need(sha(cut)==json.loads((UP/'cut-receipt.json').read_text())['cut_sha256'],'coupe aval changée');s=session(str(cut));w=[]
        for n in FINAL:
            v=archive['outputs'][n];p=M3/'real-ab'/v['file'];need(sha(p)==v['sha256'],'oracle final changé');w.append(load(p,'<f4',FINAL_SHAPE))
        v=archive['outputs']['/metricnet/Concat_30_output_0'];p=M3/'real-ab'/v['file'];need(sha(p)==v['sha256'],'oracle masque changé');mask=load(p,'<f4',tuple(v['shape']))[0,12:14].astype(bool)
        def score(f,p):
            pre=fixed_prop(f,p);y=s.run(None,{'__m3_precision__2062':pre,'__m3_precision__2074':sl});m={n:metrics(a,b,n) for n,a,b in zip(FINAL,y,w,strict=True)}
            _,ms=margins(y[0][0],y[1][0]);flips=[int(np.count_nonzero(a!=b)) for a,b in zip(ms,mask,strict=True)]
            return {'flow_metrics':m,'mask_flips':flips,'preflow_max_abs_to_oracle_half':float(np.max(np.abs(pre-q(oo)))),
                    'flow_and_mask_subset_admitted':all(eligible(m[n],base[n],n) for n in FINAL) and max(flips)<=17}
        results=report['combos'];results['stock-both']=score(sf,sp);results['oracle-half-both']=score(of,op)
        need(not results['stock-both']['flow_and_mask_subset_admitted'] and results['oracle-half-both']['flow_and_mask_subset_admitted'],'oracle-half control non discriminant; stop avant F-only/P-only')
        results['oracle-half-fine-flow']=score(of,sp);results['oracle-half-local-probabilities']=score(sf,op)
        f=results['oracle-half-fine-flow']['flow_and_mask_subset_admitted'];p=results['oracle-half-local-probabilities']['flow_and_mask_subset_admitted']
        report['decision']=('fine-flow-dominant under fixed stock arithmetic' if f and not p else 'local-probability-dominant under fixed stock arithmetic' if p and not f else 'ambiguous or both needed under fixed stock arithmetic; stop')
        report['status']='completed';print(report['decision'])
    except BaseException as e:report['error']=str(e);raise
    finally:out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
