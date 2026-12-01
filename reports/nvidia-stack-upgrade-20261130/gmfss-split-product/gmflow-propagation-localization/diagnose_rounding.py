#!/usr/bin/env python3
"""Vérification unique de l'ordre GEMV stridé en 4 voies, aucun nouveau combo ni GPU."""
import json
import math
from pathlib import Path

import numpy as np

from prepare import HERE,F,P,B,H,W,FLOW_SHAPE,P_SHAPE,FEATURE_SHAPE,STOCK_F,STOCK_P,STOCK_OUT,sha,need,session

STOCK=Path('/dev/shm/kirari-gmflow-propagation-marked-v1/real-ab');ORACLE=Path('/dev/shm/kirari-gmflow-propagation-oracle-real-ab-v1')
TACTIC='sm50_xmma_cublas_gemvx_f16f16_f32_f32_nn_n_int32_unit_n_launch_param32x4x4_strided_unit_stride'


def main():
    prior=json.loads((HERE/'attribution-local-real-ab-v1.json').read_text());need(prior['status']=='stopped' and prior['stock_replay']['half_boundary_different_codes']==3,'précédente porte différente')
    capture=json.loads((HERE/'stock-capture-v1.json').read_text());need(capture['status']=='completed','capture invalide')
    cb=capture['cases']['real-ab']['callbacks'];ref=json.loads((ORACLE/'reference.json').read_text());meta=json.loads((HERE/'cpu-cut-receipt.json').read_text())
    inspector=json.loads((STOCK/'actual.layers.json').read_text());layers=[x for x in inspector['Layers'] if x.get('Metadata')=='[ONNX Layer: /flownet/feature_flow_attn_1/MatMul_1]']
    need(len(layers)==1 and layers[0]['TacticName']==TACTIC,'tactique différente')
    cut=HERE/'propagation-cut-f32.onnx';need(sha(cut)==meta['cut_sha256'],'coupe changée');s=session(str(cut));report={'gpu':False,'inspector_sha256':sha(STOCK/'actual.layers.json'),'tactic':layers[0],'models':{},'mismatches':[]}
    for label,d,fmt in [('stock',STOCK,'<f2'),('oracle',ORACLE,'<f4')]:
        ext='f16' if label=='stock' else 'f32';names=[p+'.'+ext for p in ('fine-flow','local-probabilities','pre-flow')]
        for name,tap in zip(names,(STOCK_F,STOCK_P,STOCK_OUT),strict=True):need(sha(d/name)==(cb[tap]['shared_sha256'] if label=='stock' else ref['taps'][name]),'tap changé')
        flow=np.fromfile(d/names[0],fmt).astype('f4').reshape(FLOW_SHAPE);p=np.fromfile(d/names[1],fmt).astype('f4').reshape(P_SHAPE);target=np.fromfile(d/names[2],fmt).reshape(FLOW_SHAPE)
        pad=np.pad(flow,((0,0),(0,0),(1,1),(1,1)));weights=p.reshape(B,H,W,9)
        vec=np.stack([pad[:,:,dy:dy+H,dx:dx+W] for dy in range(3) for dx in range(3)],-1)
        terms=vec*weights[:,None];seq=np.zeros(FLOW_SHAPE,np.float32)
        for i in range(9):seq+=terms[...,i]
        wide=(vec.astype('f8')*weights[:,None].astype('f8')).sum(-1)
        # Un seul arbre plausible tiré du nom 32x4x4, aucune recherche par tête ou pixel.
        lane0=(terms[...,0]+terms[...,4])+terms[...,8];lane1=terms[...,1]+terms[...,5]
        lane2=terms[...,2]+terms[...,6];lane3=terms[...,3]+terms[...,7]
        tree=(lane0+lane2)+(lane1+lane3)
        ort=s.run(None,{F:flow,P:p,meta['feature_tensor']:np.zeros(FEATURE_SHAPE,np.float32)})[0]
        stats={};bits='u2' if label=='stock' else 'u4'
        for n,x in [('ort',ort),('sequential_fp32',seq),('wide_fp64',wide),('strided4_fp32_tree',tree)]:
            y=x.astype(fmt);stats[n]={'different_native_codes':int(np.count_nonzero(y.view(bits)!=target.view(bits))),
                 'max_abs':float(np.max(np.abs(y.astype('f4')-target.astype('f4')))),
                 'different_half_codes':int(np.count_nonzero(x.astype('<f2').view('u2')!=target.astype('<f2').view('u2')))}
        report['models'][label]=stats
        if label=='stock':
            rounded=ort.astype('f2');idx=np.argwhere(rounded.view('u2')!=target.view('u2'));need(len(idx)==3,'3 cas précédents ont changé')
            for b,c,y,x in idx:
                exact=math.fsum(float(v)*float(w) for v,w in zip(vec[b,c,y,x],weights[b,y,x],strict=True))
                report['mismatches'].append({'coordinate_BCYX':[int(b),int(c),int(y),int(x)],'stock_half_bits':hex(int(target.view('u2')[b,c,y,x])),
                      'ort_half_bits':hex(int(rounded.view('u2')[b,c,y,x])),'stock':float(target[b,c,y,x]),'ort_raw':float(ort[b,c,y,x]),
                      'exact_sum':exact,'exact_sum_rounded_half':float(np.float16(exact)),'strided4_raw':float(tree[b,c,y,x]),
                      'strided4_half':float(np.float16(tree[b,c,y,x]))})
    a,b=report['models']['stock']['strided4_fp32_tree'],report['models']['oracle']['strided4_fp32_tree']
    need(a['different_native_codes']==0 and b['different_native_codes']==14256 and b['different_half_codes']==1,'résultat de vérification différent')
    report['attribution_allowed']=False;report['decision']='Modèle strided4 exact stock seulement; même modèle oracle non exact FP32 et même une différence à la frontière half. Stop garde inchangée, aucun combo.'
    out=HERE/'rounding-diagnostic-v1.json';need(not out.exists(),'reçu existant');out.write_text(json.dumps(report,indent=2)+'\n');print(report['decision'])


if __name__=='__main__':main()
