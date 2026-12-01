#!/usr/bin/env python3
"""Future attribution CPU de l'unique frontière locale; refuse toute preuve stock/oracle incomplète."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

from prepare import HERE,ROOT,UP,F,P,OUT,FLOW_SHAPE,P_SHAPE,FEATURE_SHAPE,STOCK_F,STOCK_P,STOCK_OUT,SOURCE_SHA,sha,need,session

sys.path.insert(0,str(UP));sys.path.insert(0,str(ROOT/'tools/bench/span_native'))
from indexed_callbacks import verify_case_receipt
from gmflow_m3 import OUTPUTS,raw_filename,metrics,eligible
from gmflow_mask_probe import margins

M3=ROOT/'build/chantier-nvidia/lot3-gmflow-m3.AEiSBV/cpu';MANIFEST_SHA='19fdc9fb95e4ad4717451e7919c8e2ceee94185f1c9521261be2aab3cc14d48a'
AUDIT=HERE.parent/'gmflow-fullcold-audit-v2';STOCK_PLAN_SHA='2a9fe9d6bbfe46e8d07fa8baf58236033f2c7793ba095331ad24d6f2b77fea9d'
STOCK_LOGITS='/flownet/upsampler/upsampler.2/Conv_output_0';LOGIT_SHAPE=(2,144,72,120);FINAL=('/Div_1_output_0','/Div_2_output_0');FINAL_SHAPE=(1,2,576,960)
TAPS={STOCK_F:('fine-flow.f16',FLOW_SHAPE),STOCK_P:('local-probabilities.f16',P_SHAPE),STOCK_OUT:('pre-flow.f16',FLOW_SHAPE),STOCK_LOGITS:('logits.f16',LOGIT_SHAPE)}


def load(p,dtype,shape):
    a=np.fromfile(p,dtype).reshape(shape);need(np.isfinite(a).all(),'non fini '+str(p));return a.astype(np.float32)


def q(a):return a.astype('<f2').astype('f4')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--case',choices=('real-ab','mire-translation'),default='real-ab')
    ap.add_argument('--stock',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--indexed-receipt',type=Path,required=True)
    ap.add_argument('--marked-plan',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    need(a.out.parent.resolve()==HERE and not a.out.exists(),'reçu neuf local');stock=a.stock;ref=a.reference
    report={'case':a.case,'scope':'teacher-forced seule propagation locale + tête stock; aucun moteur candidat','status':'stopped'}
    try:
        global_proof=json.loads(a.indexed_receipt.read_text());need(global_proof['stock_source_sha256']==SOURCE_SHA and global_proof['stock_plan_sha256']==STOCK_PLAN_SHA and
             global_proof['plan_sha256']==sha(a.marked_plan),'plan instrumenté/provenance diffèrent')
        callbacks=verify_case_receipt(stock,a.case,TAPS,global_proof,global_proof['plan_sha256']);report['callbacks']=callbacks
        need(sha(M3/'manifest.json')==MANIFEST_SHA,'manifest M3 changé');archive=json.loads((M3/'manifest.json').read_text())['cases'][a.case]
        need(sha(stock/raw_filename('frames','input',(1,6,1152,1920)))==archive['input_sha256'],'input stock différent')
        baseline=json.loads((AUDIT/a.case/'metrics.json').read_text())
        for name,shape in OUTPUTS.items():need(sha(stock/raw_filename(name,'output',shape))==baseline[name]['sha256_raw'],'binding stock changé '+name)
        if a.case=='real-ab':
            prior=json.loads((UP/'attribution-real-ab-v1.json').read_text());
            for name in (STOCK_OUT,STOCK_LOGITS):need(callbacks[name]['shared_sha256']==prior['indexed_callbacks'][name]['shared_sha256'],'ancien tap stock changé '+name)
        r=json.loads((ref/'reference.json').read_text());need(r['case']==a.case and r['manifest_sha256']==MANIFEST_SHA and r['source_sha256']==SOURCE_SHA and r['input_sha256']==archive['input_sha256'] and r['ort']=='1.31.0' and
            set(r['checks'])==set(OUTPUTS) and all(v['bit_identical'] for v in r['checks'].values()),'oracle marqué non exact')
        for name,digest in r['taps'].items():need(sha(ref/name)==digest,'tap oracle changé')
        need(set(r['taps'])=={'fine-flow.f32','local-probabilities.f32','pre-flow.f32'},'taps oracle incomplets')
        sf=load(stock/'fine-flow.f16','<f2',FLOW_SHAPE);sp=load(stock/'local-probabilities.f16','<f2',P_SHAPE)
        so=load(stock/'pre-flow.f16','<f2',FLOW_SHAPE);sl=load(stock/'logits.f16','<f2',LOGIT_SHAPE)
        of=load(ref/'fine-flow.f32','<f4',FLOW_SHAPE);op=load(ref/'local-probabilities.f32','<f4',P_SHAPE);oo=load(ref/'pre-flow.f32','<f4',FLOW_SHAPE)
        for label,p,tol in [('stock',sp,3e-3),('oracle',op,2e-6)]:
            need(p.min()>=0 and p.max()<=1 and np.max(np.abs(p.sum(axis=-1)-1))<=tol,'distribution Softmax '+label)
        cpu=json.loads((HERE/'cpu-cut-receipt.json').read_text());cut=HERE/'propagation-cut-f32.onnx';need(sha(cut)==cpu['cut_sha256'],'coupe locale changée')
        s=session(str(cut));feature=np.zeros(FEATURE_SHAPE,np.float32);feature_name=cpu['feature_tensor']
        def prop(f,p):return s.run(None,{F:f,P:p,feature_name:feature})[0]
        oraw=prop(of,op);need(np.array_equal(oraw,oo),'coupe ne reproduit pas le préflot oracle bit-exact')
        raw=prop(sf,sp);report['stock_replay']={'fp32_tail_to_stock_max_abs':float(np.max(np.abs(raw-so))),
              'half_boundary_exact':bool(np.array_equal(q(raw),so)),'half_boundary_different_codes':int(np.count_nonzero(q(raw)!=so))}
        need(report['stock_replay']['half_boundary_exact'],'P·V stock non reproduit, attribution entrée non recevable')
        uc=UP/'upsample-cut-fp32.onnx';need(sha(uc)==json.loads((UP/'cut-receipt.json').read_text())['cut_sha256'],'coupe aval modifiée')
        us=session(str(uc));w=[]
        for name in FINAL:
            v=archive['outputs'][name];rpath=M3/a.case/v['file'];need(sha(rpath)==v['sha256'],'oracle final changé');w.append(load(rpath,'<f4',FINAL_SHAPE))
        role='/metricnet/Concat_30_output_0';v=archive['outputs'][role];rpath=M3/a.case/v['file'];need(sha(rpath)==v['sha256'],'oracle mask changé');mask=load(rpath,'<f4',tuple(v['shape']))[0,12:14].astype(bool)
        def evaluate(pre):
            # Preserve stock F16 *output storage* even for teacher-forced FP32 internal values.
            vals=us.run(None,{'__m3_precision__2062':q(pre),'__m3_precision__2074':sl})
            m={name:metrics(g,e,name) for name,g,e in zip(FINAL,vals,w,strict=True)}
            _,ms=margins(vals[0][0],vals[1][0]);flips=[int(np.count_nonzero(a!=b)) for a,b in zip(ms,mask,strict=True)]
            return {'flow_metrics':m,'mask_flips':flips,'flow_and_mask_subset_admitted':all(eligible(m[n],baseline[n],n) for n in FINAL) and max(flips)<=17}
        results={}
        for name,f,p in [('oracle-both',of,op),('stock-both',sf,sp),('oracle-fine-flow',of,sp),('oracle-local-probabilities',sf,op)]:
            v=prop(f,p);results[name]=evaluate(v);results[name]['preflow_max_abs_to_oracle']=float(np.max(np.abs(q(v)-q(oo))))
        report['combos']=results
        need(results['oracle-both']['flow_and_mask_subset_admitted'] and not results['stock-both']['flow_and_mask_subset_admitted'],'contrôle causal non discriminant')
        flow=results['oracle-fine-flow']['flow_and_mask_subset_admitted'];prob=results['oracle-local-probabilities']['flow_and_mask_subset_admitted']
        report['decision']=('fine-flow-dominant; no blind precision variant' if flow and not prob else
                            'local-probability-dominant; only test Q/K exact stock local precision mechanism' if prob and not flow else
                            'ambiguous or both needed; stop isolated correction')
        report['status']='completed';print(report['decision'])
    except BaseException as e:
        report['error']=str(e);raise
    finally:a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
