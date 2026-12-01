"""Qualify independently rebuilt 4K plans against CPU FP32 for the two frozen synthetic patterns."""
import json, sys, hashlib
from pathlib import Path
import numpy as np
import onnxruntime as ort

root=Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0,str(root/'tools/bench/qualite')); import fp32
sys.path.insert(0,str(root/'tools/bench/span_native')); from qualify_trt_linear import metrics, candidate_eligible
case=Path(sys.argv[1]); model=Path('/tmp/kirari-drba4k-prewarm-20261129/model.onnx')
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
opts=ort.SessionOptions(); opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
opts.intra_op_num_threads=4; opts.inter_op_num_threads=1
session=ort.InferenceSession(fp32.promoted_bytes(str(model)),opts,providers=['CPUExecutionProvider'])
feed={n:np.fromfile(case/f'{n}.f16',dtype='<f2').reshape(1,7,2176,3840).astype(np.float32) for n in ('pair01','pair12')}
print('Oracle CPU lancé',flush=True)
oracle,=session.run(None,feed)
del feed
assert oracle.shape==(1,3,2176,3840) and np.isfinite(oracle).all()
groups=((0,1),(1,2),(2,3))
a,b=(np.fromfile(case/f'{n}.f16',dtype='<f2').reshape(oracle.shape) for n in ('baseline','candidate'))
base=metrics(a,oracle,groups); got=metrics(b,oracle,groups); relative=metrics(b,a,groups)
eligible=candidate_eligible(got,base,50.,groups)
result={'ort':ort.__version__,'model_sha256':sha(model),'inputs':{n:sha(case/f'{n}.f16') for n in ('pair01','pair12')},
        'output_sha256':{n:sha(case/f'{n}.f16') for n in ('baseline','candidate')},
        'oracle_sha256':hashlib.sha256(oracle.tobytes()).hexdigest(),'baseline':base,'candidate':got,
        'relative':relative,'eligible':eligible,'guard':'>=50 dB and existing per-role relative guard'}
(case/'metrics.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result),flush=True)
sys.exit(0 if eligible else 1)
