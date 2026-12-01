"""One CPU-only exact-graph arithmetic schedule control on translation M3, no gate changes."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort

from probe import HERE,ROOT,CPU,SOURCE,MANIFEST_SHA,sha,m3,baseline,M3,check,dump
sys.path.insert(0,str(ROOT/'tools/bench/qualite'))
import fp32


def arr_sha(value):return hashlib.sha256(value.tobytes()).hexdigest()


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,required=True);v=a.parse_args();out=v.out.resolve()
    check(out.parent==HERE and not out.exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only/output')
    check(ort.__version__=='1.31.0' and sha(SOURCE)==m3.MODEL_SHA256 and sha(CPU/'manifest.json')==MANIFEST_SHA,'source/ORT oracle identity')
    manifest=m3.verify_prepare(type('Args',(),{'prepared':CPU,'model':SOURCE})());name='mire-translation';case=CPU/name
    oracle=manifest['cases'][name];x=np.fromfile(case/'input.f16','<f2').reshape(m3.SHAPE).astype(np.float32)
    bases={label:baseline(folder,name) for label,folder in (('trt113',M3/'production-113'),('trt115',M3/'fast/baseline'))}
    raw=fp32.promoted_bytes(str(SOURCE));out.mkdir();results={}
    dump(out/'contract.json',{'gpu':False,'scope':'same promoted graph, weights, dtype, input bits; only ORT graph optimizations level differs',
                              'source_sha256':m3.MODEL_SHA256,'promoted_bytes_sha256':hashlib.sha256(raw).hexdigest(),'oracle_manifest_sha256':MANIFEST_SHA,
                              'case':name,'input_sha256':oracle['input_sha256'],'provider':'CPUExecutionProvider','threads':4,
                              'schedule':['ORT_ENABLE_ALL','ORT_DISABLE_ALL'],'gates':'original M3 45/55 floors + both historical eligible'})
    for level in ('ORT_ENABLE_ALL','ORT_DISABLE_ALL'):
        opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1;opt.enable_cpu_mem_arena=False;opt.enable_mem_pattern=False
        opt.graph_optimization_level=getattr(ort.GraphOptimizationLevel,level);start=time.monotonic()
        sess=ort.InferenceSession(raw,opt,providers=['CPUExecutionProvider'],enable_fallback=0)
        check(sess.get_providers()==['CPUExecutionProvider'],'provider');values=sess.run(list(m3.OUTPUTS),{'frames':x});seconds=time.monotonic()-start
        rows={}
        for i,((role,shape),value) in enumerate(zip(m3.OUTPUTS.items(),values,strict=True)):
            ref=np.fromfile(case/oracle['outputs'][role]['file'],'<f4').reshape(shape)
            check(value.dtype==np.float32 and value.shape==shape and np.isfinite(value).all(),'dtype/shape/nonfinite')
            half=value.astype(np.float16);metric=m3.metrics(half,ref,role);exact=m3.metrics(value,ref,role)
            row={'fp32_equal':bool(np.array_equal(value,ref)),
                 'fp32_sha256':arr_sha(value),'fp32_metrics':exact,'fp16_metrics':metric,'fp32_eligible_against':{k:m3.eligible(exact,b[role],role) for k,b in bases.items()},
                 'fp16_eligible_against':{k:m3.eligible(metric,b[role],role) for k,b in bases.items()}}
            if role.startswith('/metricnet/'):
                check(np.all(np.isin(value[:,12:14],(0,1))) and np.all(np.isin(ref[:,12:14],(0,1))),'mask non binaire')
                row['mask_flips']=[int(np.count_nonzero(value[:,ch]!=ref[:,ch])) for ch in (12,13)]
            if level=='ORT_DISABLE_ALL':
                filename=f'alternate-{i:02}.f32';value.tofile(out/filename);row['raw']={'file':filename,'sha256':sha(out/filename)}
            rows[role]=row
        result={'seconds_descriptive':seconds,'rows':rows,'fp32_pass':sum(all(r['fp32_eligible_against'].values()) for r in rows.values()),
                'fp16_pass':sum(all(r['fp16_eligible_against'].values()) for r in rows.values()),'all_fp32_exact':all(r['fp32_equal'] for r in rows.values())}
        dump(out/(level+'.json'),result);results[level]=result
        if level=='ORT_ENABLE_ALL':check(result['all_fp32_exact'] and result['fp16_pass']==9,'témoin oracle reproduction')
        del sess,values;gc.collect()
        print(level,result['fp32_pass'],result['fp16_pass'],rows['/metricnet/Concat_30_output_0']['mask_flips'],flush=True)
    dump(out/'decision.json',{'gpu':False,'complete':True,'same_model':True,'results':results,'scope':'reference schedule sensitivity, cannot qualify a GPU candidate or lower guard'})


if __name__=='__main__':main()
