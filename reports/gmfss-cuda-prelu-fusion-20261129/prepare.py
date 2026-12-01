"""CPU-only real GridNet inputs and independent isolated FP32 conv reference."""
import argparse
from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
import onnxruntime as ort

p = argparse.ArgumentParser()
p.add_argument('--oracle', type=Path, required=True)
p.add_argument('--fp32-tools', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
args = p.parse_args()
sys.path.insert(0, str(args.fp32_tools))
from fp32 import promote

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.inter_op_num_threads = 1
def session(model):
    return ort.InferenceSession(model.SerializeToString(), sess_options=opts,
                                providers=['CPUExecutionProvider'])

g = onnx.load(args.oracle / 'gridnet.onnx')
nodes = {n.name:n for n in g.graph.node}
producers = {v:n for n in g.graph.node for v in n.output}
init = {x.name:numpy_helper.to_array(x) for x in g.graph.initializer}
for n in g.graph.node:
    if n.op_type == 'Constant':
        for a in n.attribute:
            if a.name == 'value':
                init[n.output[0]] = numpy_helper.to_array(a.t)

cases = [('residual_model_01',64,576,960),('residual_model_11',128,288,480),('residual_model_21',192,144,240)]
def slope(base,i):
    m = nodes[f'/fusionnet/{base}/{base}.{i}/Mul']
    return float(next(init[x].item() for x in m.input if x in init and init[x].size == 1))

names=[]
for base,c,h,w in cases:
    sub = nodes[f'/fusionnet/{base}/{base}.0/Sub']
    relu = producers[sub.input[0]]
    assert relu.op_type == 'Relu'
    names.append(relu.input[0])

pg = promote(g)
del pg.graph.output[:]
for name,(_,c,h,w) in zip(names,cases):
    pg.graph.output.append(helper.make_tensor_value_info(name,T.FLOAT,[1,c,h,w]))
sess = session(pg)
feed={}
for x in sess.get_inputs():
    filename = 'ifnet' if x.name.startswith('/ifnet/') else x.name
    feed[x.name] = np.fromfile(args.oracle/'inputs'/f'{filename}.f16',np.float16).reshape(x.shape).astype(np.float32)
inputs = sess.run(names,feed)

def pack(w,ct=64):
    # [N,C,ky,kx] -> stock MMA B fragment packing; independent from CUDA harness.
    n,c,_,_=w.shape
    a=w.reshape(n,c,9).view(np.uint16)
    out=[]
    for tile in range(n//ct):
      for tap in range(9):
       for k in range(c//16):
        for pair in range(ct//16):
         for lane in range(32):
          for j in range(2):
           o=tile*ct+(2*pair+j)*8+lane//4
           z=k*16+2*(lane%4)
           for dz in (0,8):
            out.append(int(a[o,z+dz,tap]) | (int(a[o,z+dz+1,tap]) << 16))
    return np.asarray(out,dtype=np.uint32)

def conv_ref(x,w,b,si,so):
    # Independent ONNX CPU convolution on quantized input, with native rounding boundaries.
    z=np.where(x.astype(np.float32)<0,x.astype(np.float32)*np.float32(si),x.astype(np.float32)).astype(np.float16)
    v=z.astype(np.float32)
    shape=list(v.shape)
    m=helper.make_model(helper.make_graph([helper.make_node('Conv',['x','w','b'],['y'],pads=[1,1,1,1])],
      'oracle',[helper.make_tensor_value_info('x',T.FLOAT,shape)],
      [helper.make_tensor_value_info('y',T.FLOAT,shape)],
      [numpy_helper.from_array(w.astype(np.float32),'w'),numpy_helper.from_array(b.astype(np.float32),'b')]),
      opset_imports=[helper.make_opsetid('',18)])
    m.ir_version=10
    y=session(m).run(None,{'x':v})[0].astype(np.float16).astype(np.float32)
    y=np.where(y<0,y*so,y).astype(np.float16)
    return y

for (base,c,h,w),x in zip(cases,inputs):
    d=args.out/base; d.mkdir(parents=True,exist_ok=True)
    ww=np.asarray(init['gmfss.fusionnet.'+base+'.1.weight'],np.float16)
    b=np.asarray(init['gmfss.fusionnet.'+base+'.1.bias'],np.float32)
    si,so=slope(base,0),slope(base,2)
    assert x.shape==(1,c,h,w) and ww.shape==(c,c,3,3) and np.isfinite(x).all()
    packed=pack(ww)
    packed.tofile(d/'weights.u32')
    b.tofile(d/'bias.f32')
    np.full(c,so,np.float32).tofile(d/'slope.f32')
    for tag,im in [('full',x),('odd',x[:,:,3:16,5:24])]:
        im=im.astype(np.float16)
        ref=conv_ref(im,ww,b,si,so)
        im.transpose(0,2,3,1).copy().tofile(d/f'{tag}.input.f16')
        ref.transpose(0,2,3,1).copy().tofile(d/f'{tag}.ref.f16')
    (d/'meta.txt').write_text(f'{c} {h} {w} {si:.9g} {so:.9g}\n')
    print(base,c,h,w,si,so,'real intermediate',names[cases.index((base,c,h,w))],flush=True)
