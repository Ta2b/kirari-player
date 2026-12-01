"""CPU-only direct FP16 rounding attribution from authenticated translation bytes."""
import sys
from pathlib import Path
import numpy as np

import probe as p

out=Path(sys.argv[1]).resolve();p.check(out.parent==p.HERE,'private output')
manifest,_=p.preflight();p.check(p.verify_capture(out,manifest)['historical_raw_sha_matches']==27,'capture not authenticated')
name='mire-translation';proof=manifest['cases'][name]['outputs'];case=p.CPU/name;cap=out/name;result={}
for role,shape in p.m3.OUTPUTS.items():
    oracle=np.fromfile(case/proof[role]['file'],'<f4').reshape(shape)
    observed=np.fromfile(p.raw_path(cap,role),'<f2').reshape(shape)
    rounded=oracle.astype('<f2');excess=np.abs(observed.astype(np.float32)-rounded.astype(np.float32))
    result[role]={'bits_equal':int(np.count_nonzero(observed.view('<u2')==rounded.view('<u2'))),'count':observed.size,
        'numerically_equal':int(np.count_nonzero(observed==rounded)), 'max_abs_excess':float(excess.max()),'p99_excess':float(np.quantile(excess,.99)),
        'observed_raw_sha':p.sha(p.raw_path(cap,role)),'oracle_rounded_sha':p.mask.arr_sha(rounded)}
p.check(all(result[k]['bits_equal']==result[k]['count'] for k in ('half0','half1')),'RGB is not exact FP16 rounding')
p.dump(out/'translation-boundary-rounding.json',{'complete':True,'scope':'pure FP32->RNE FP16 output rounding vs captured TRT; no new inference','results':result})
