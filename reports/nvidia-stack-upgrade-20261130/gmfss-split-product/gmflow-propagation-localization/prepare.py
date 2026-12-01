#!/usr/bin/env python3
"""Coupe CPU de la dernière propagation locale GMFlow, aucune variante moteur ni GPU."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3];UP=HERE.parent/'gmflow-upsample-localization'
FULL=ROOT/'build/chantier-nvidia/lot3-gmflow-full-control-20261129/variant/model.onnx'
SOURCE=Path('/tmp/kirari-gmfss-conv-cache-20261129/profil/.cache/kirari/modeles/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62-natif1-576x960-3a97c5c7739732c7-flow.onnx')
FULL_SHA='f7ee7aa3910a94f841935f73959f5c436bc70ad5ff3e778d2f04bf91981dbcf2';SOURCE_SHA='d69a40b565a3bf7041523f045ddc6b53cac724228a68b51211b4a4e2104cef6a'
B,H,W,C=2,72,120,2
FLOW_SHAPE=(B,C,H,W);P_SHAPE=(B*H*W,1,9);FEATURE_SHAPE=(B,128,H,W)
STOCK_F='/flownet/Add_28_output_0';STOCK_P='/flownet/feature_flow_attn_1/Softmax_output_0';STOCK_OUT='/flownet/feature_flow_attn_1/Transpose_6_output_0'
F='__m3_precision__2030';P='__m3_precision__2059';OUT='__m3_precision__2062'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def need(v,why):
    if not v:raise RuntimeError(why)


def cut():
    need(sha(FULL)==FULL_SHA and sha(SOURCE)==SOURCE_SHA,'modèle changé')
    stock=onnx.load(SOURCE);m=onnx.load(FULL);g=m.graph
    sources={n.name:n for n in stock.graph.node};nodes={n.name:n for n in g.node}
    for name,original,converted in (('/flownet/Add_28',STOCK_F,F),('/flownet/feature_flow_attn_1/Softmax',STOCK_P,P),
                                    ('/flownet/feature_flow_attn_1/Transpose_6',STOCK_OUT,OUT)):
        need(sources[name].output[0]==original and nodes[name].output[0]==converted,'frontière modèle différente')
    # Only the *shape* of the feature is needed by original shape machinery (3 Shape ops).
    feature=nodes['/flownet/transformer_1/Transpose_3'].output[0]
    boundaries={F,P,feature};producers={o:i for i,n in enumerate(g.node) for o in n.output};initial={i.name:i for i in g.initializer}
    indices=set();used=set();todo=[OUT]
    while todo:
        edge=todo.pop()
        if edge in boundaries or edge=='':continue
        if edge in initial:used.add(edge);continue
        i=producers[edge]
        if i in indices:continue
        indices.add(i);todo.extend(g.node[i].input)
    selected=[g.node[i] for i in sorted(indices)];hist=Counter(n.op_type for n in selected)
    need(len(selected)==87 and hist['MatMul']==1 and hist['Pad']==1 and hist['Transpose']==3,'coupe différente')
    need(not set(hist)&{'Conv','Gemm','GridSample','Softmax'},'op calcul inattendu')
    feature_users=[n.name for n in selected if feature in n.input];need(len(feature_users)==3 and all(nodes[n].op_type=='Shape' for n in feature_users),'valeurs feature réellement lues')
    info=lambda name,shape:helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,shape)
    graph=helper.make_graph(selected,'gmflow-last-local-propagation-original-cut',
                           [info(F,FLOW_SHAPE),info(P,P_SHAPE),info(feature,FEATURE_SHAPE)],[info(OUT,FLOW_SHAPE)],
                           initializer=[initial[name] for name in sorted(used)])
    result=onnx.ModelProto();result.CopyFrom(m);result.graph.CopyFrom(graph);onnx.checker.check_model(result)
    inferred=onnx.shape_inference.infer_shapes(result,strict_mode=True,check_type=True);shapes={v.name:tuple(d.dim_value for d in v.type.tensor_type.shape.dim) for v in (*inferred.graph.input,*inferred.graph.output,*inferred.graph.value_info)}
    # Shape inference cannot specialize all dynamic Reshape shapes in old ONNX; the runtime
    # shape and exact one-hot neighbour order are checked below independently.
    return result,feature,feature_users,hist,shapes


def oracle(flow,p):
    need(flow.shape==FLOW_SHAPE and p.shape==P_SHAPE,'forme propagation')
    weights=p.reshape(B,H,W,9)
    padded=np.pad(flow,((0,0),(0,0),(1,1),(1,1)));out=np.zeros_like(flow)
    # ONNX Pad/Gather_y/Gather_x then transpose [B,C,dy,dx,y,x].
    for dy in range(3):
        for dx in range(3):out+=padded[:,:,dy:dy+H,dx:dx+W]*weights[:,:,:,3*dy+dx][:,None]
    return out


def session(model):
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1;opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(model,opts,providers=['CPUExecutionProvider'])


def main():
    result,feature,users,hist,shapes=cut();out=HERE/'propagation-cut-f32.onnx';rec=HERE/'cpu-cut-receipt.json'
    need(not out.exists() and not rec.exists(),'preuve existante');s=session(result.SerializeToString());dummy=np.zeros(FEATURE_SHAPE,np.float32)
    flow=np.arange(np.prod(FLOW_SHAPE),dtype=np.float32).reshape(FLOW_SHAPE)/np.float32(16)-100
    for index in range(9):
        p=np.zeros(P_SHAPE,np.float32);p[:,:,index]=1
        got=s.run(None,{F:flow,P:p,feature:dummy})[0];want=oracle(flow,p)
        need(np.array_equal(got,want),'ordre 9 voisins ou zéro padding différent')
    rng=np.random.default_rng(20261130);flow=rng.uniform(-1,1,FLOW_SHAPE).astype('f4');p=rng.random(P_SHAPE,dtype=np.float32);p/=p.sum(axis=-1,keepdims=True)
    got=s.run(None,{F:flow,P:p,feature:dummy})[0];want=oracle(flow,p);d=got-want
    need(got.shape==FLOW_SHAPE and np.isfinite(got).all() and np.max(np.abs(d))<=2e-6,'oracle pondéré invalide')
    # Dummy values are shape-only, no actual feature data is required in this teacher-forced tail.
    dummy.fill(42);need(np.array_equal(got,s.run(None,{F:flow,P:p,feature:dummy})[0]),'dépendance feature non shape')
    onnx.save(result,out)
    report={'scope':'CPU original local propagation cut, only shape input synthetic; no GPU or whole ORT','stock_source_sha256':SOURCE_SHA,'full_control_source_sha256':FULL_SHA,
            'cut_sha256':sha(out),'ops':dict(hist),'nodes':sum(hist.values()),'ort':ort.__version__,'feature_shape_only_users':users,'feature_tensor':feature,
            'taps':{'fine_flow':{'stock_name':STOCK_F,'control_name':F,'shape':FLOW_SHAPE,'stock_dtype':'HALF'},
                    'local_probabilities':{'stock_name':STOCK_P,'control_name':P,'shape':P_SHAPE,'stock_dtype':'HALF'},
                    'propagated_flow':{'stock_name':STOCK_OUT,'control_name':OUT,'shape':FLOW_SHAPE,'stock_dtype':'HALF'}},
            'onehot_neighbour_order_exact':9,'weighted_max_abs':float(np.max(np.abs(d))),'weighted_rmse':float(np.sqrt(np.mean(d*d))),
            'boundary_f16_preserves_existing_m3_gate_on_real_ab':{'oracle_preflow_f16_quant_max':1.902692e-6,'psnr_db':[93.5677020524,92.3653775317],'mask_flips':[0,0]}}
    rec.write_text(json.dumps(report,indent=2)+'\n');print('CPU cut PASS 87 nodes, 9/9 onehot exact; max',report['weighted_max_abs'])


if __name__=='__main__':main()
