"""Oracle F4 réel + synthetic, sans GPU ni intermédiaire disque."""
from pathlib import Path
import hashlib
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
import triton

assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('TRITON_INTERPRET')=='1'
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT=Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0,str(ROOT/'tools/bench/span_native'))
from winograd_db import BT43,G43,AT43,chunked_sum,conv_direct,conv_winograd
from span_c64_followup import X as INPUT_LAYER,session as prefix_session,pack
from qualify_trt_linear import metrics,candidate_eligible
from f4 import input_transform,phase_mma,output_transform

OUT=Path(__file__).parent
MODEL=ROOT/'build/chantier-nvidia/lot0-span-tactics/static.onnx'
PREFIX=ROOT/'build/chantier-nvidia/lot3-span-c64-block4-20261129/cpu/prefix.onnx'
ACT_MANIFEST=PREFIX.with_name('manifest.json')
IMAGE=ROOT/'build/chantier-nvidia/lot0-span-abba/input.f16'
NODE='/block_4/c1_r/eval_conv/Conv'
GROUPS=tuple((i,i+1) for i in range(64))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def hashes_array(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


def as_half(a):
    return np.clip(a,-65504.,65504.).astype(np.float16)


def finish(y,b,relu=True):
    value=as_half(y).astype(np.float32)+b[:,None,None]
    if relu: value=np.maximum(value,0.)
    return as_half(value)


def ref_ort(x,w,b,model):
    from onnx import helper, numpy_helper, TensorProto
    i=helper.make_tensor_value_info('x',TensorProto.FLOAT,[1,*x.shape])
    o=helper.make_tensor_value_info('y',TensorProto.FLOAT,[1,*x.shape])
    nodes=[helper.make_node('Conv',['x','w','b'],['tmp'],pads=[1]*4),helper.make_node('Relu',['tmp'],['y'])]
    g=helper.make_graph(nodes,'oracle-direct-fp32',[i],[o],[numpy_helper.from_array(w.astype(np.float32),'w'),numpy_helper.from_array(b.astype(np.float32),'b')])
    m=helper.make_model(g,opset_imports=model.opset_import,ir_version=model.ir_version)
    onnx.checker.check_model(m)
    opts=ort.SessionOptions(); opts.intra_op_num_threads=opts.inter_op_num_threads=1
    s=ort.InferenceSession(m.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    assert s.get_providers()==['CPUExecutionProvider']
    return s.run(['y'],{'x':x[None].astype(np.float32)})[0]


def full_stage_oracle(x,w,b):
    _,h,wd=x.shape
    th,tw=triton.cdiv(h,4),triton.cdiv(wd,4)
    xp=np.pad(x,((0,0),(1,th*4-h+1),(1,tw*4-wd+1)))
    tiles=np.stack([np.stack([xp[:,i:i+th*4:4,j:j+tw*4:4] for j in range(6)],-1) for i in range(6)],-2)
    v=np.einsum('pi,ctwij,qj->pqtwc',BT43,tiles.astype(np.float64),BT43).astype(np.float32).astype(np.float16).reshape(36,th*tw,64)
    u=np.einsum('pi,ocij,qj->pqco',G43,w.astype(np.float64),G43).astype(np.float32).astype(np.float16).reshape(36,64,64)
    mm=np.stack([chunked_sum(v[p],u[p],'f16') for p in range(36)]).astype(np.float16)
    yy=np.einsum('ip,pqtwo,jq->otiwj',AT43,mm.reshape(6,6,th,tw,64).astype(np.float64),AT43)
    yy=yy.reshape(64,th*4,tw*4)[:,:h,:wd].astype(np.float32)
    expected=finish(yy,b)
    # Existing independent staged implementation of the whole inverse transform.
    other=finish(conv_winograd(x,w,'wino43','f16'),b)
    assert np.array_equal(expected,other)
    return v,u,mm,expected


def run_case(name,x,w,b,model,report):
    _,h,wd=x.shape; n=triton.cdiv(h,4)*triton.cdiv(wd,4); cap=24
    v,u,m,expected=full_stage_oracle(x,w,b)
    src=torch.from_numpy(np.ascontiguousarray(x.transpose(1,2,0)))
    dest=torch.full((h,wd,64),float('nan'),dtype=torch.float16)
    tu=torch.from_numpy(u); tb=torch.from_numpy(b)
    record={'shape':list(x.shape),'input_sha':hashes_array(x),'input_range':[float(x.min()),float(x.max())],
            'bands':[]}
    for start in range(0,n,cap):
        active=min(cap,n-start)
        tv=torch.full((36,cap,64),float('nan'),dtype=torch.float16)
        tm=torch.full_like(tv,float('nan'))
        input_transform[(triton.cdiv(cap,2),1)](src,tv,start,active,wd,h,cap,2,64,num_warps=4)
        phase_mma[(triton.cdiv(cap,32),1,36)](tv,tu,tm,active,cap,32,64,num_warps=4,num_stages=1)
        output_transform[(triton.cdiv(cap,2),1)](tm,tb,dest,start,active,wd,h,cap,2,64,True,num_warps=4)
        observed_v=tv.numpy()[:,:active]; observed_m=tm.numpy()[:,:active]
        assert np.isfinite(observed_v).all() and np.isfinite(observed_m).all()
        assert np.isnan(tv.numpy()[:,active:]).all() and np.isnan(tm.numpy()[:,active:]).all()
        ref_v=v[:,start:start+active]; ref_m=m[:,start:start+active]
        record['bands'].append({'start':start,'active':active,
               'v_different_words':int(np.count_nonzero(observed_v.view(np.uint16)!=ref_v.view(np.uint16))),
               'v_max_abs':float(np.max(np.abs(observed_v.astype(np.float32)-ref_v.astype(np.float32)))),
               'm_different_words':int(np.count_nonzero(observed_m.view(np.uint16)!=ref_m.view(np.uint16))),
               'm_max_abs':float(np.max(np.abs(observed_m.astype(np.float32)-ref_m.astype(np.float32))))})
    got=dest.numpy().transpose(2,0,1)
    assert np.isfinite(got).all()
    ref=ref_ort(x,w,b,model)
    direct=finish(conv_direct(x,w,1,'f16'),b)
    record['output_different_words']=int(np.count_nonzero(got.view(np.uint16)!=expected.view(np.uint16)))
    record['output_max_vs_staged']=float(np.max(np.abs(got.astype(np.float32)-expected.astype(np.float32))))
    record['oracle_direct']=metrics(direct[None],ref,GROUPS)
    record['oracle_f4_staged']=metrics(expected[None],ref,GROUPS)
    record['oracle_f4_interpreter']=metrics(got[None],ref,GROUPS)
    record['f4_gate_vs_direct']=bool(candidate_eligible(record['oracle_f4_interpreter'],record['oracle_direct'],55.,GROUPS))
    record['staged_gate_vs_direct']=bool(candidate_eligible(record['oracle_f4_staged'],record['oracle_direct'],55.,GROUPS))
    report['cases'][name]=record
    print(name,'direct/F4 minimum dB',record['oracle_direct']['min_psnr_db'],record['oracle_f4_interpreter']['min_psnr_db'],
          'gate',record['f4_gate_vs_direct'],'max diff vs staged',record['output_max_vs_staged'],flush=True)
    (OUT/'cpu.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def main():
    manifest=json.loads(ACT_MANIFEST.read_text())
    assert sha(MODEL)==manifest['model_sha256'] and sha(PREFIX)==manifest['models']['prefix']
    assert sha(IMAGE)==manifest['m1']['cases']['pair-1']['input_sha256']
    model=onnx.load(MODEL)
    node=next(n for n in model.graph.node if n.name==NODE)
    relu=next(n for n in model.graph.node if node.output[0] in n.input)
    assert node.op_type=='Conv' and relu.op_type=='Relu' and node.input[0]==INPUT_LAYER
    attr={a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
    assert attr['pads']==[1]*4 and attr['strides']==[1,1] and attr['dilations']==[1,1] and attr['group']==1
    init={t.name:onnx.numpy_helper.to_array(t) for t in model.graph.initializer}
    w=init[node.input[1]]; b=init[node.input[2]].astype(np.float32)
    assert w.shape==(64,64,3,3) and w.dtype==np.float16 and b.shape==(64,)
    report={'model_sha':sha(MODEL),'image_sha':sha(IMAGE),'prefix_sha':sha(PREFIX),'node':NODE,
            'weight_sha':hashes_array(w),'bias_sha':hashes_array(b), 'ort':ort.__version__,'triton':triton.__version__,
            'cases':{},'band_production_capacity':1920}
    s=prefix_session(onnx.load(PREFIX),1,['input'],[INPUT_LAYER])
    (activation,)=s.run([INPUT_LAYER],{'input':np.fromfile(IMAGE,dtype='<f2').reshape(1,3,1080,1920).astype(np.float32)})
    assert activation.dtype==np.float32 and activation.shape==(1,64,540,960) and np.isfinite(activation).all()
    half=activation.astype(np.float16)
    report['activation_hwc8_sha']=hashes_array(pack(half,'hwc8'))
    report['same_previous_activation_sha']=report['activation_hwc8_sha']==manifest['cases']['pair-1']['x_hwc8_sha256']
    print('actual activation',report['activation_hwc8_sha'],'prior equal',report['same_previous_activation_sha'],flush=True)
    real=np.array(half[0,:,211:230,401:448],copy=True)
    del activation,half,s
    rng=np.random.default_rng(43129)
    synthetic=(rng.standard_normal(real.shape)*np.float32(real.std(dtype=np.float32))).astype(np.float16)
    for name,x in (('real-odd-19x47',real),('signed-odd-19x47',synthetic)):
        run_case(name,x,w,b,model,report)


if __name__=='__main__': main()
