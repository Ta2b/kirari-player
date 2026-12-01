#!/usr/bin/env python3
"""CPU-only exact Add_28 contract; no whole inference, no GPU and no model variant."""
from collections import deque
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper,numpy_helper

HERE=Path(__file__).resolve().parent;PREV=HERE.parent/'gmflow-propagation-localization';ROOT=HERE.parents[3]
sys.path.insert(0,str(PREV))
from prepare import SOURCE,SOURCE_SHA,FULL,FULL_SHA,FLOW_SHAPE,P_SHAPE,STOCK_F,STOCK_P,STOCK_OUT,sha,need
from analyze import STOCK_LOGITS,LOGIT_SHAPE

COARSE='/flownet/Mul_16_output_0';RESIDUAL='/flownet/Cast_60_output_0'
WORK=ROOT/'build/chantier-nvidia/gmflow-add28-marked-20261130-v1'
ORACLE=ROOT/'build/chantier-nvidia/gmflow-add28-oracle-real-ab-20261130-v1'
TAPS={COARSE:('coarse-flow.f16',FLOW_SHAPE),RESIDUAL:('local-residual.f16',FLOW_SHAPE),**{
      STOCK_F:('fine-flow.f16',FLOW_SHAPE),STOCK_P:('local-probabilities.f16',P_SHAPE),STOCK_OUT:('pre-flow.f16',FLOW_SHAPE),STOCK_LOGITS:('logits.f16',LOGIT_SHAPE)}}


def q(x):return np.asarray(x).astype('<f2').astype('f4')


def add_half(c,r):
    """Half + Half, binary32 addition then exact Half round-to-nearest-even."""
    return q(q(c)+q(r))


def data_path(g,start,target):
    consumers={}
    for n in g.node:
        for v in n.input:consumers.setdefault(v,[]).append(n)
    todo=deque([(start,[])]);seen=set()
    while todo:
        v,path=todo.popleft()
        if v in seen:continue
        seen.add(v)
        for n in consumers.get(v,[]):
            if n.op_type in ('Shape','Size'):continue
            nxt=path+[n.name]
            if n.name==target:return nxt
            todo.extend((o,nxt) for o in n.output)
    return []


def main():
    prev=json.loads((PREV/'attribution-stock-arithmetic-real-ab-v1.json').read_text());need(prev['status']=='completed' and prev['decision']=='fine-flow-dominant under fixed stock arithmetic','attribution précédente non causale')
    need(sha(SOURCE)==SOURCE_SHA and sha(FULL)==FULL_SHA,'source changée');m=onnx.shape_inference.infer_shapes(onnx.load(SOURCE),strict_mode=True,check_type=True);g=m.graph
    names={n.name:n for n in g.node};types={v.name:v.type.tensor_type.elem_type for v in (*g.input,*g.output,*g.value_info)}
    add=names['/flownet/Add_28'];need(add.op_type=='Add' and list(add.input)==[COARSE,RESIDUAL] and list(add.output)==[STOCK_F],'add changé')
    need(all(types[v]==onnx.TensorProto.FLOAT16 for v in (COARSE,RESIDUAL,STOCK_F)),'précision Add stock différente')
    resize=names['/flownet/Resize'];attr={a.name:helper.get_attribute_value(a) for a in resize.attribute}
    need(resize.input[0]=='/flownet/feature_flow_attn/Transpose_3_output_0' and attr['coordinate_transformation_mode']==b'align_corners' and attr['mode']==b'linear','coarse resize différent')
    def constant(n):return numpy_helper.to_array(helper.get_attribute_value(names[n].attribute[0])).tolist()
    need(constant('/flownet/Constant_135')==[1.,1.,2.,2.] and constant('/flownet/Constant_136')==2.,'facteurs coarse différents')
    sub=names['/flownet/Sub_7'];cast=names['/flownet/Cast_60'];mm=names['/flownet/MatMul_2'];sm=names['/flownet/Softmax_1']
    need(list(cast.input)==[sub.output[0]] and types[sub.output[0]]==types[mm.output[0]]==onnx.TensorProto.FLOAT and types[sm.output[0]]==onnx.TensorProto.FLOAT16,'résidu précision antérieure différente')
    path=data_path(g,COARSE,'/flownet/Cast_60');need(path and '/flownet/GridSample' in path and '/flownet/Softmax_1' in path,'couplage coarse→local absent')
    # Compare RNE half results with wider independent arithmetic for random, ties, extrema and subnormals.
    values=np.arange(65536,dtype='u2').view('<f2');finite=values[np.isfinite(values)]
    rng=np.random.default_rng(28);a=rng.choice(finite,1000000);b=rng.choice(finite,1000000)
    special=np.asarray([0.,-0.,np.float16(2**-24),np.float16(-2**-24),np.float16(2**-14),np.float16(2**-11),np.float16(-2**-11),1.,-1.,65504.,-65504.],dtype='<f2')
    aa=np.concatenate([a,np.tile(finite,len(special))]);bb=np.concatenate([b,np.repeat(special,len(finite))])
    with np.errstate(over='ignore'):
        result=add_half(aa,bb).astype('<f2');oracle=(aa.astype('f8')+bb.astype('f8')).astype('<f2')
    need(np.array_equal(result.view('u2'),oracle.view('u2')),'addition Half double-rounding inattendue')
    report={'gpu':False,'scope':'Add_28 stock static proof and independent half addition, no inference','source_sha256':SOURCE_SHA,
            'previous_attribution_sha256':sha(PREV/'attribution-stock-arithmetic-real-ab-v1.json'),'old_taps_retained':list(TAPS)[2:],
            'coarse':{'name':COARSE,'shape':FLOW_SHAPE,'dtype':'HALF','resize':'linear align_corners','scale':[1,1,2,2],'mul':2},
            'residual':{'name':RESIDUAL,'shape':FLOW_SHAPE,'dtype':'HALF','producer':'Cast_60 from FP32 Sub_7/MatMul_2','local_softmax_dtype':'HALF'},
            'fine':{'name':STOCK_F,'shape':FLOW_SHAPE,'dtype':'HALF'},'coarse_to_residual_data_path':path,
            'synthetic_half_add_cases':int(aa.size),'half_add_bits_exact_vs_fp64':True,'taps':{n:{'file':s[0],'shape':s[1]} for n,s in TAPS.items()}}
    out=HERE/'cpu-contract.json';need(not out.exists(),'preuve existante');out.write_text(json.dumps(report,indent=2)+'\n');print('CPU Add28 contract PASS',aa.size,'half additions; coarse coupled to residual')


if __name__=='__main__':main()
