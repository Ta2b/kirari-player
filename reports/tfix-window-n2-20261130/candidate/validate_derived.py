"""Vérifier sur CPU la dérivation C++ réellement proposée, contre N6 et l'ancien N2."""
import json
from pathlib import Path
import sys
import numpy as np
import onnx
import onnxruntime as ort

job=Path(__file__).resolve().parent
root=job.parents[2]
sys.path.insert(0,str(root/'tools/bench/span_native'))
from prepare_rife_block_inputs import capture_model

old=root/'reports/tfix-libaji033-20261130/partitions-half-derive/conf-batch2.onnx'
stock=next((root/'build/chantier-nvidia/upgrade-11.5-20261130/combined-11.5/profil/.cache/kirari/modeles').glob('*temporalfix*s1*540x960*conf.onnx'))
a,b,c=map(onnx.load,[job/'conf-n2-derived.onnx',old,stock])
onnx.checker.check_model(a,full_check=True)
for m in (b,c):
    assert [n.SerializeToString() for n in a.graph.node]==[n.SerializeToString() for n in m.graph.node]
    assert {x.name:x.SerializeToString() for x in a.graph.initializer}=={x.name:x.SerializeToString() for x in m.graph.initializer}
opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
x=np.fromfile('/tmp/kirari-tfix-s1-conf-first13-20261129/conf-first013.input.f16',dtype='<f2').reshape(6,25,270,480).astype('f4')
name=a.graph.output[0].name
outputs=[]
for m,n in [(a,2),(b,2),(c,6)]:
    promoted=capture_model(m,{name:[n,1,270,480]})
    sess=ort.InferenceSession(promoted.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    assert sess.get_providers()==['CPUExecutionProvider']
    y=np.concatenate([sess.run([name],{m.graph.input[0].name:x[i:i+n]})[0] for i in range(0,6,n)])
    assert y.shape==(6,1,270,480) and np.isfinite(y).all();outputs.append(y)
result={'providers':['CPUExecutionProvider'],'ort_version':ort.__version__,'input':'first013 conf N6',
        'nodes_exact':len(a.graph.node),'initializers_exact':len(a.graph.initializer), 'comparisons':[]}
for tag,y in [('historical N2',outputs[1]),('stock N6',outputs[2])]:
    result['comparisons'].append({'ref':tag,'exact_fp32':bool(np.array_equal(outputs[0],y)),
      'absmax':float(np.max(np.abs(outputs[0]-y))),
      'half_diff':int(np.count_nonzero(outputs[0].astype('f2').view('u2')!=y.astype('f2').view('u2'))), 'words':y.size})
assert all(v['exact_fp32'] and v['half_diff']==0 for v in result['comparisons'])
print(json.dumps(result,indent=2))
