#!/usr/bin/env python3
"""CPU-only preflight / after one distinct mixed-prefix Vulkan capture, unchanged 55 dB guard."""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import onnx

import stage_oracle as s
from grid_compare import require, sha

HERE=Path(__file__).resolve().parent
BUILD=HERE/'mixed-build-v1.json'
ROOT=Path('/dev/shm/kirari-rife-mixed-prefix-v1')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group(required=True);m.add_argument('--before',action='store_true');m.add_argument('--after',action='store_true')
    p.add_argument('--scene',choices=('stress','anime','calibration'),required=True);p.add_argument('--capture-log',type=Path);a=p.parse_args()
    dest=ROOT/a.scene;cache=ROOT/'cache/vulkan';output=HERE/f'mixed-{a.scene}-v1.json';receipt=json.loads(BUILD.read_text());old=json.loads((HERE/'rife425-calibration-stage-gpu.json').read_text())
    require(not output.exists(),'reçu déjà présent : pas de reroll')
    result={'scope':'one private direct resident mixed-prefix case; threshold unchanged; no player/benchmark',
            'scene':a.scene,'mixed_build_sha256':sha(BUILD),'cpu_analysis_only':True}
    if a.after:
        require(a.capture_log and a.capture_log.is_file(),'journal manquant');result['capture_log_sha256']=sha(a.capture_log)
    try:
        require(sha(receipt['binary'])==receipt['binary_sha256'],'binaire différent')
        for n,r in receipt['models'].items():require(sha(r['file'])==r['sha256'],f'modèle modifié : {n}')
        for path,digest in old['source_sha256'].items():require(sha(path)==digest,'oracle source modifié')
        source=Path(receipt['inputs'][a.scene]['path']);require(sha(source)==receipt['inputs'][a.scene]['sha256'],'entrée originale modifiée')
        actual_cache={f.name:sha(f) for f in cache.glob('*.ajpvk')}
        require(all(actual_cache.get(n)==h for n,h in receipt['cache_initial'].items()),'cache half B2–4 modifié')
        if a.scene!='stress':
            previous=json.loads((HERE/'mixed-stress-v1.json').read_text())
            require(previous['status']=='completed' and actual_cache==previous['cache_after'] and sha(cache/'autotune.tsv')==previous['autotune_after_sha256'],'stress vert/cache chaud identique requis')
        if a.before:
            require(not list(dest.glob('*.f*')),'dumps déjà présents')
            if a.scene=='stress':
                require(actual_cache==receipt['cache_initial'] and sha(cache/'autotune.tsv')==receipt['autotune_initial_sha256'],'préfixe FP32 pas froid')
            print(json.dumps({'preflight':'PASS','scene':a.scene,'cache_initial_half':len(receipt['cache_initial']),
                              'binary_sha256':receipt['binary_sha256'],'gpu_accessed':False,'timeout_bound_s':600 if a.scene=='stress' else 90}));return 0
        text=a.capture_log.read_text(errors='strict');assertions=re.search(r'All tests passed \((\d+) assertions in 1 test case\)',text)
        require(assertions and int(assertions[1])>100 and '734b8f770247bd1e82eb5a94bb031e31' in text and 'NVIDIA 620.70.06' in text,'journal GPU invalide')
        require(len(actual_cache)==6,'doit y avoir exactement six artefacts')
        new=set(actual_cache)-set(receipt['cache_initial']);require(len(new)==3 and all(any(f'-{n}.fp32-' in f for f in new) for n in ('encode','bloc0','bloc1')),'trois caches FP32 distincts non attestés')
        result.update(assertions=int(assertions[1]),cache_after=actual_cache,autotune_after_sha256=sha(cache/'autotune.tsv'))
        h,w=s.H,s.W;reduction=(8,8,4,2,1)
        specs={'input':((11,h,w),'<f2'),'output':((3,h,w),'<f2'),'rgb':((6,h,w),'<f4'),'encode':((8,h,w),'<f4')}
        for k,d in enumerate(reduction):
            q='<f4' if k<2 else '<f2';specs[f'X{k}']=((15 if k==0 else 28,h//d,w//d),q);specs[f'Y{k}']=((52,h//d//2,w//d//2),q)
        expect={f'{name}.f{16 if dtype=="<f2" else 32}':int(np.prod(shape))*np.dtype(dtype).itemsize for name,(shape,dtype) in specs.items()}
        require({f.name:f.stat().st_size for f in dest.glob('*.f*')}==expect,'14 dumps de tailles/types non conformes')
        result['raw_sha256']={f.name:sha(f) for f in dest.glob('*.f*')}
        def read(name):
            shape,dtype=specs[name];fp='f16' if dtype=='<f2' else 'f32';return np.fromfile(dest/(name+'.'+fp),dtype).astype(np.float32).reshape(shape)
        data=read('input');rgb=read('rgb');e=read('encode');image=read('output')
        expected=np.fromfile(source,'<f4').reshape(11,h,w)
        require((dest/'input.f16').read_bytes()==expected.astype('<f2').tobytes(),'input f16 changé')
        require((dest/'rgb.f32').read_bytes()==expected[:6].astype('<f4').tobytes(),'cast GPU RGB non exact')
        result['input_and_fp32_cast_byte_exact']=True
        require(all(np.isfinite(read(name)).all() for name in specs),'capture non finie')
        model=onnx.load(s.DUMPS/'rife_v4.25-promoted.onnx');whole=s.session(model,2);ref=s.run(whole,data[None])[0];del model,whole
        result['output_to_whole']=s.metric(image,ref);result['historical_signature']=s.historical_signature(image,ref,data)
        sessions=[]
        for i,n in enumerate(('encode','bloc0','bloc1','bloc2','bloc3','bloc4')):
            mod=s.promote(onnx.load(receipt['models'][n]['file']));shape=(1,4,h,w) if i==0 else (1,*specs[f'Y{i-1}'][0]);s.shape_output(mod,shape);sessions.append(s.session(mod,2))
        del mod
        e_cpu=np.concatenate([s.run(sessions[0],rgb[3*j:3*j+3][None])[0] for j in range(2)])
        result['encode_teacher']=s.metric(e,e_cpu);ys=[];result['blocks']=[]
        for k,d in enumerate(reduction):
            x,y=read(f'X{k}'),read(f'Y{k}');q=s.rounder(k>=2)
            xt=s.glue(data,e,ys,reduction,k,q,data);yt=q(s.run(sessions[k+1],x[None])[0]);ys.append(y)
            result['blocks'].append({'k':k,'precision':'fp32' if k<2 else 'fp16',
                                     'glue_teacher':s.metric(x,xt),'piece_teacher':s.metric(y,yt)})
        im,flow,mask=s.finish(data,x,y,s.rounder(True),data)
        result['finish_teacher']=s.metric(image,im)
        result['flow_range']=[float(flow.min()),float(flow.max())];result['mask_range']=[float(mask.min()),float(mask.max())]
        metric=result['output_to_whole'];result['admitted_55db']=bool(metric['finite'] and (metric['rmse']==0 or (metric['db_unit'] is not None and metric['db_unit']>=55.)))
        result['status']='completed' if result['admitted_55db'] else 'red-unchanged-gate'
    except Exception as e:
        if not a.after:raise
        result.update(status='stopped',reason=str(e))
    if a.after:
        output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps({k:result.get(k) for k in ('status','scene','reason','admitted_55db','output_to_whole')}));return 0 if result['status']=='completed' else 3


if __name__=='__main__':sys.exit(main())
