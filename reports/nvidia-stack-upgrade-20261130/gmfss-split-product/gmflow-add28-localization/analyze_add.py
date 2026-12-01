#!/usr/bin/env python3
"""Future causal Add28 contribution swap, exact stock arithmetic / same M3 gates, CPU only."""
import json
from pathlib import Path

import numpy as np

from prepare_add import HERE,PREV,ROOT,WORK,ORACLE,COARSE,RESIDUAL,TAPS,STOCK_F,STOCK_P,STOCK_OUT,STOCK_LOGITS,FLOW_SHAPE,P_SHAPE,LOGIT_SHAPE,SOURCE_SHA,sha,need,q,add_half
from analyze import UP,M3,MANIFEST_SHA,AUDIT,STOCK_PLAN_SHA,FINAL,FINAL_SHAPE,OUTPUTS,raw_filename,load,session,metrics,eligible,margins,verify_case_receipt
from analyze_stock_arithmetic import fixed_prop

STOCK=WORK/'real-ab';OLD_REF=Path('/dev/shm/kirari-gmflow-propagation-oracle-real-ab-v1')


def main():
    out=HERE/'attribution-add28-real-ab-v1.json';need(not out.exists(),'preuve existante, aucun reroll')
    report={'scope':'Add28 teacher-forced exact stock half add, propagation stock exact, same P/logits stock; no candidate engine','case':'real-ab','gpu':False,'status':'stopped','combos':{}}
    try:
        prior=json.loads((PREV/'attribution-stock-arithmetic-real-ab-v1.json').read_text());need(prior['decision']=='fine-flow-dominant under fixed stock arithmetic','cause précédente absente')
        cap=json.loads((HERE/'stock-capture-v1.json').read_text());need(cap['stock_source_sha256']==SOURCE_SHA and cap['stock_plan_sha256']==STOCK_PLAN_SHA and sha(WORK/'marked.engine')==cap['plan_sha256'],'plan marché différent')
        cb=verify_case_receipt(STOCK,'real-ab',TAPS,cap,cap['plan_sha256']);old=json.loads((PREV/'stock-capture-v1.json').read_text())['cases']['real-ab']['callbacks']
        for name in list(TAPS)[2:]:need(cb[name]['shared_sha256']==old[name]['shared_sha256'],'ancien tap stock changé '+name)
        need(sha(M3/'manifest.json')==MANIFEST_SHA,'manifest changé');archive=json.loads((M3/'manifest.json').read_text())['cases']['real-ab'];base=json.loads((AUDIT/'real-ab/metrics.json').read_text())
        need(sha(STOCK/raw_filename('frames','input',(1,6,1152,1920)))==archive['input_sha256'],'input changé')
        for n,shape in OUTPUTS.items():need(sha(STOCK/raw_filename(n,'output',shape))==base[n]['sha256_raw'],'binding changé '+n)
        ref=json.loads((ORACLE/'reference.json').read_text());old_ref=json.loads((OLD_REF/'reference.json').read_text())
        need(ref['source_sha256']==SOURCE_SHA and ref['manifest_sha256']==MANIFEST_SHA and ref['input_sha256']==archive['input_sha256'] and ref['ort']=='1.31.0' and set(ref['checks'])==set(OUTPUTS) and all(v['bit_identical'] for v in ref['checks'].values()) and ref['add_fp32_bit_exact'],'oracle marqué différent')
        for n,d in ref['taps'].items():need(sha(ORACLE/n)==d,'tap oracle changé')
        for n,d in old_ref['taps'].items():need(ref['taps'][n]==d,'ancien oracle F/P/O changé')
        sc=load(STOCK/'coarse-flow.f16','<f2',FLOW_SHAPE);sr=load(STOCK/'local-residual.f16','<f2',FLOW_SHAPE)
        sf=load(STOCK/'fine-flow.f16','<f2',FLOW_SHAPE);sp=load(STOCK/'local-probabilities.f16','<f2',P_SHAPE)
        so=load(STOCK/'pre-flow.f16','<f2',FLOW_SHAPE);sl=load(STOCK/'logits.f16','<f2',LOGIT_SHAPE)
        oc=load(ORACLE/'coarse-flow.f32','<f4',FLOW_SHAPE);orr=load(ORACLE/'local-residual.f32','<f4',FLOW_SHAPE);of=load(ORACLE/'fine-flow.f32','<f4',FLOW_SHAPE)
        need(np.array_equal((oc+orr).view('u4'),of.view('u4')),'oracle Add28 non exact')
        f0=add_half(sc,sr);o0=fixed_prop(f0,sp)
        report['stock_add_exact_codes']=int(np.count_nonzero(f0.astype('f2').view('u2')==sf.astype('f2').view('u2')))
        report['stock_propagation_exact_codes']=int(np.count_nonzero(o0.astype('f2').view('u2')==so.astype('f2').view('u2')))
        need(report['stock_add_exact_codes']==sf.size and report['stock_propagation_exact_codes']==so.size,'stock Add ou propagation non exact, aucune attribution')
        report['term_error_descriptive']={}
        for n,s,g in [('coarse',sc,oc),('residual',sr,orr)]:
            d=s-q(g);report['term_error_descriptive'][n]={'max_abs':float(np.max(np.abs(d))),'rmse':float(np.sqrt(np.mean(d*d))),
                           'stock_range':[float(s.min()),float(s.max())],'oracle_range':[float(g.min()),float(g.max())]}
        cut=UP/'upsample-cut-fp32.onnx';need(sha(cut)==json.loads((UP/'cut-receipt.json').read_text())['cut_sha256'],'coupe aval changée');s=session(str(cut));w=[]
        for n in FINAL:
            v=archive['outputs'][n];p=M3/'real-ab'/v['file'];need(sha(p)==v['sha256'],'oracle final changé');w.append(load(p,'<f4',FINAL_SHAPE))
        v=archive['outputs']['/metricnet/Concat_30_output_0'];p=M3/'real-ab'/v['file'];need(sha(p)==v['sha256'],'oracle mask changé');mask=load(p,'<f4',tuple(v['shape']))[0,12:14].astype(bool)
        def score(c,r):
            f=add_half(c,r);o=fixed_prop(f,sp);y=s.run(None,{'__m3_precision__2062':o,'__m3_precision__2074':sl});m={n:metrics(a,b,n) for n,a,b in zip(FINAL,y,w,strict=True)}
            _,ms=margins(y[0][0],y[1][0]);flips=[int(np.count_nonzero(a!=b)) for a,b in zip(ms,mask,strict=True)]
            return {'flow_metrics':m,'mask_flips':flips,'fine_max_abs_to_oracle_half':float(np.max(np.abs(f-q(of)))),
                    'flow_and_mask_subset_admitted':all(eligible(m[n],base[n],n) for n in FINAL) and max(flips)<=17}
        result=report['combos'];result['stock-both']=score(sc,sr);result['oracle-half-both']=score(oc,orr)
        need(not result['stock-both']['flow_and_mask_subset_admitted'] and result['oracle-half-both']['flow_and_mask_subset_admitted'],'oracle two half terms control non discriminant; stop')
        result['oracle-half-coarse']=score(oc,sr);result['oracle-half-local-residual']=score(sc,orr)
        c=result['oracle-half-coarse']['flow_and_mask_subset_admitted'];r=result['oracle-half-local-residual']['flow_and_mask_subset_admitted']
        report['decision']=('coarse contribution dominant at Add28; upstream localization before precision mechanism' if c and not r else
                            'fine residual contribution dominant at Add28; local score precision hypothesis only, exact same Q/K before build' if r and not c else
                            'both needed or ambiguous; stop isolated precision hypothesis')
        report['caveat']='coarse output also drives local warp/second transformer/residual; substitution isolates final additive contribution, not physical independence';report['status']='completed';print(report['decision'])
    except BaseException as e:report['error']=str(e);raise
    finally:out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
