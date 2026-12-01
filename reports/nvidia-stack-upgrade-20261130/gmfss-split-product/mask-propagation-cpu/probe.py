"""CPU teacher-forced GMFSS mask influence: exact weights/flows/features; only channels12/13 vary."""
import argparse
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import onnx
from onnx import helper,numpy_helper
import onnxruntime as ort

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3];PARENT=HERE.parent;BUILD=ROOT/'build/chantier-nvidia'
sys.path.insert(0,str(PARENT));import midpoint_cpu as mid
sys.path.insert(0,str(ROOT/'tools/bench/span_native'));import gmflow_m3 as m3
sys.path.insert(0,str(ROOT/'tools/bench/qualite'));import fp32
CPU=BUILD/'lot3-gmflow-m3.AEiSBV/cpu';BASE=BUILD/'lot3-gmflow-m3.AEiSBV/fast/baseline'
SOURCE=Path('/tmp/kirari-gmfss-conv-cache-20261129/profil/.cache/kirari/modeles/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62-natif1-576x960-3a97c5c7739732c7-flow.onnx')
MANIFEST_SHA='19fdc9fb95e4ad4717451e7919c8e2ceee94185f1c9521261be2aab3cc14d48a';METRIC='/metricnet/Concat_30_output_0'
TAIL={ 'motion0_1':'/metricnet/Slice_8_output_0','motion0_2':'/Resize_7_output_0','motion0_3':'/Resize_9_output_0',
       'motion1_1':'/metricnet/Slice_9_output_0','motion1_2':'/Resize_11_output_0','motion1_3':'/Resize_13_output_0'}
FLOW={ 'motion0_1':'/Div_1_output_0','motion0_2':'/Mul_2_output_0','motion0_3':'/Mul_3_output_0',
       'motion1_1':'/Div_2_output_0','motion1_2':'/Mul_4_output_0','motion1_3':'/Mul_5_output_0'}
TAIL_PATH=HERE/'metric-tail-f32.onnx';LIB=HERE/'libsplat_memory.so'
ORT_CUDA=PARENT/'ort-cuda-control/gpu-v2-cudnn';SCHEDULE=PARENT/'ort-cuda-control/oracle-schedule-v1'
CASES=('mire-translation','real-ab')


def sha(path):return m3.digest(Path(path))
def check(ok,why):m3.require(ok,why)
def dump(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
def rec(path):
    p=Path(path);return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}
def arr_sha(x):return hashlib.sha256(x.tobytes()).hexdigest()


def make_tail():
    m=fp32.promote(onnx.load(mid.PAIR));g=m.graph;prod={o:i for i,n in enumerate(g.node) for o in n.output};initial={v.name:v for v in g.initializer}
    need={};kept=set();used_initial=set()
    def visit(name):
        if not name or name==METRIC or name in need:return
        need[name]=True
        if name in initial:used_initial.add(name);return
        check(name in prod,'tail depends on another graph input: '+name)
        i=prod[name];kept.add(i)
        for inp in g.node[i].input:visit(inp)
    for n in TAIL.values():visit(n)
    nodes=[g.node[i] for i in sorted(kept)]
    outputs=[helper.make_tensor_value_info(n,onnx.TensorProto.FLOAT,(1,1,*mid.PAIR_SHAPES[k][2:])) for k,n in TAIL.items()]
    cut=helper.make_model(helper.make_graph(nodes,'gmfss_metric_tail_exact',[helper.make_tensor_value_info(METRIC,onnx.TensorProto.FLOAT,m3.OUTPUTS[METRIC])],outputs,
                                           initializer=[t for t in g.initializer if t.name in used_initial]),opset_imports=m.opset_import)
    cut.ir_version=m.ir_version;onnx.checker.check_model(cut);data=cut.SerializeToString()
    if TAIL_PATH.exists():check(TAIL_PATH.read_bytes()==data,'existing tail changed')
    else:TAIL_PATH.write_bytes(data)
    return {'nodes':len(nodes),'initializers':len(used_initial),'model':rec(TAIL_PATH),'inputs':[METRIC],'outputs':list(TAIL.values()),
            'no_other_data_inputs':True,'nodes_original_order':True}


def metric_weights():
    m=onnx.load(mid.PAIR);w=numpy_helper.to_array(next(t for t in m.graph.initializer if t.name=='gmfss.metricnet.metric_in.weight'))
    check(w.shape==(64,14,3,3) and w.dtype==np.float16,'first conv weight shape')
    return {'shape':list(w.shape),'channels':{str(c):{'nonzero':int(np.count_nonzero(w[:,c])),'size':int(w[:,c].size),
        'max_abs':float(np.max(np.abs(w[:,c]))),'l1':float(np.abs(w[:,c].astype(np.float32)).sum())} for c in (12,13)}}


def captured_masks(manifest):
    decision=json.loads((ORT_CUDA/'decision.json').read_text());check(decision['placement_pass'] and decision['tested']==27,'CUDA EP receipt')
    scratch=Path(decision['scratch']);recs={}
    alt=json.loads((SCHEDULE/'ORT_DISABLE_ALL.json').read_text());check(alt['fp32_pass']==8 and alt['rows'][METRIC]['mask_flips']==[24,32],'CPU schedule receipt')
    for name in CASES:
        oracle=manifest['cases'][name]['outputs'][METRIC];op=CPU/name/oracle['file'];ref=np.fromfile(op,'<f4').reshape(m3.OUTPUTS[METRIC])
        check(sha(op)==oracle['sha256'] and np.all(np.isin(ref[:,12:14],(0,1))),'oracle masks')
        rows={}
        old=json.loads((BASE/name/'metrics.json').read_text())[METRIC];p=BASE/name/m3.raw_filename(METRIC,'output',m3.OUTPUTS[METRIC]);check(sha(p)==old['sha256_raw'],'historical TRT capture')
        rows['trt115-stock']={'file':rec(p),'dtype':'<f2','scope':'authentic historical TRT stock fast baseline, not full-control'}
        actual=decision['results'][name][METRIC];p=scratch/name/m3.raw_filename(METRIC,'output',m3.OUTPUTS[METRIC]);check(sha(p)==actual['output_sha256'],'ORT CUDA capture')
        rows['ort-cuda-fp32']={'file':rec(p),'dtype':'<f2','scope':'authentic CUDA EP full-control result'}
        if name=='mire-translation':
            r=alt['rows'][METRIC]['raw'];p=SCHEDULE/r['file'];check(sha(p)==r['sha256'],'CPU schedule capture')
            rows['cpu-disable-all']={'file':rec(p),'dtype':'<f4','scope':'same promoted graph ORT CPU DISABLE_ALL, not new weights'}
        for v in rows.values():
            x=np.fromfile(v['file']['path'],v['dtype']).reshape(m3.OUTPUTS[METRIC]);check(np.all(np.isin(x[:,12:14],(0,1))),'binary mask capture')
            v['flips']=[int(np.count_nonzero(x[:,c]!=ref[:,c])) for c in (12,13)]
        recs[name]=rows
    absent=BUILD/'lot3-gmflow-full-control-20261129/qualified/mire-translation'/m3.raw_filename(METRIC,'output',m3.OUTPUTS[METRIC])
    check(not absent.exists(),'full-control raw unexpectedly available; revise protocol before run')
    return recs


def preflight(create=False):
    check(ort.__version__=='1.31.0' and sha(SOURCE)==m3.MODEL_SHA256 and sha(CPU/'manifest.json')==MANIFEST_SHA and
          sha(mid.PAIR)==mid.PAIR_SHA and sha(mid.FUSION)==mid.FUSION_SHA,'model/oracle identity')
    manifest=m3.verify_prepare(type('Args',(),{'prepared':CPU,'model':SOURCE})());tail=make_tail() if create else json.loads((HERE/'preflight.json').read_text())['tail']
    check(sha(tail['model']['path'])==tail['model']['sha256'],'metric tail changed')
    weights=metric_weights();check(all(v['nonzero']==v['size']==576 for v in weights['channels'].values()),'mask weights')
    captures=captured_masks(manifest)
    source=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130/rc115-stack-only-candidate/src'
    code=[source/'gpu/cuda/backend/gmfss_pair_engine.cpp',source/'gpu/cuda/backend/gmfss_pair_native_net.cu',source/'gpu/cuda/backend/gmfss_kernels.cu',
          source/'app/play/upscale_gmfss.cpp',source/'kernels/ref/gmfss.cpp']
    c={'gpu':False,'scope':'teacher-forced mask channels12/13 only, all other metric input/flows/features fixed to independent FP32 oracle',
       'pair_model':rec(mid.PAIR),'fusion_model':rec(mid.FUSION),'source_sha256':m3.MODEL_SHA256,'oracle_manifest_sha256':MANIFEST_SHA,
       'tail':tail,'metric_weights':weights,'source_callpath':{p.name:rec(p) for p in code},'splat_bridge':rec(LIB),
       'capture':captures,'cases':{k:manifest['cases'][k] for k in CASES},'full_control_limitation':'TRT full-control raw removed; counts/SHA alone cannot reconstruct positions',
       'instant':0.5,'threads':4,'guard':'M3 unchanged; final RGB metrics descriptive, no promotion or new threshold'}
    if create:dump(HERE/'preflight.json',c)
    else:check(c==json.loads((HERE/'preflight.json').read_text()),'preflight changed')
    return c


def session(model):
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1;opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False
    s=ort.InferenceSession(model,opts,providers=['CPUExecutionProvider'],enable_fallback=0);check(s.get_providers()==['CPUExecutionProvider'],'CPU EP');return s


def run_named(s,inputs):
    names=[v.name for v in s.get_outputs()];res=dict(zip(names,s.run(names,inputs),strict=True))
    check(all(v.dtype==np.float32 and np.isfinite(v).all() for v in res.values()),'output nonfinite/type')
    return res


def diff(a,b):
    d=np.abs(a.astype(np.float64)-b.astype(np.float64))
    return {'bit_exact':bool(np.array_equal(a,b)),'max_abs':float(d.max()),'p99_abs':float(np.quantile(d,.99)),
            'psnr_db':float(10*np.log10(1/max(float(np.mean(d*d)),1e-30)))}


def rgb_metrics(ref,candidate):
    a=ref[0,:,36:1116].astype(np.float32);b=candidate[0,:,36:1116].astype(np.float32);d=np.abs(a.astype(np.float64)-b);pixel=d.max(axis=0)
    return {'psnr_rgb_db':[float(-10*np.log10(max(float(np.mean(x*x)),1e-30))) for x in d],
            'psnr_global_db':float(-10*np.log10(max(float(np.mean(d*d)),1e-30))), 'max_abs':float(d.max()),
            'p99_abs':float(np.quantile(d,.99)), 'mean_abs':float(np.mean(d)),
            'pixels_any_diff':int(np.count_nonzero(pixel)), 'pixels_gt_1_255':int(np.count_nonzero(pixel>1/255)),
            'pixels_gt_01':int(np.count_nonzero(pixel>.01)),'pixels_total':int(pixel.size)}


def splat_bridge():
    d=ctypes.CDLL(str(LIB));fn=d.splat_memory_f32;ptr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    fn.argtypes=[ptr,ptr,ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_float];fn.restype=ctypes.c_int
    src=np.zeros((1,1,1,2),np.float32);motion=np.zeros((1,3,1,2),np.float32);out=np.empty_like(src)
    check(fn(src,motion,out,2,1,1,.5)==0 and np.array_equal(src,out),'in-memory splat bridge smoke');return d,fn


def fusion_inputs(pair,flows,metrics,fn):
    feeds={'half0':pair['half0'],'half1':pair['half1'],'time':np.array([[[[.5]]]],np.float32)}
    for side in (0,1):
        for level in (1,2,3):
            k=f'motion{side}_{level}';name=f'feature{side}_{level}' if level==1 else f'source{side}_{level}'
            src=np.concatenate([pair[f'half{side}'],pair[name]],axis=1) if level==1 else pair[name]
            src=np.ascontiguousarray(src);motion=np.ascontiguousarray(np.concatenate([flows[k],metrics[TAIL[k]]],axis=1));out=np.empty_like(src)
            _,c,h,w=src.shape;check(fn(src,motion,out,w,h,c,.5)==0 and np.isfinite(out).all(),'CPU softsplat failed')
            feeds[f'warped{side}_{level}']=out
    check({k:v.shape for k,v in feeds.items()}==mid.FUSION_SHAPES,'fusion input shape contract');return feeds


def execute(out,c):
    check(out.parent==HERE and not out.exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only/fresh output')
    out.mkdir();dump(out/'contract.json',c);_,fn=splat_bridge();results={}
    for name in CASES:
        case=CPU/name;proof=c['cases'][name];folder=out/name;folder.mkdir();start=time.monotonic()
        x=np.fromfile(case/'input.f16','<f2').reshape(m3.SHAPE).astype(np.float32)
        p=session(fp32.promoted_bytes(str(mid.PAIR)));pair=run_named(p,{'frames':x});del p;gc.collect()
        check({k:v.shape for k,v in pair.items()}==mid.PAIR_SHAPES,'whole pair shape')
        flows={k:np.fromfile(case/proof['outputs'][v]['file'],'<f4').reshape(m3.OUTPUTS[v]) for k,v in FLOW.items()}
        original=np.fromfile(case/proof['outputs'][METRIC]['file'],'<f4').reshape(m3.OUTPUTS[METRIC])
        tail=session(str(TAIL_PATH));reference_metrics=run_named(tail,{METRIC:original});checks={}
        for k,v in FLOW.items():checks[k+'_flow']=diff(pair[k][:,:2],flows[k]);checks[k+'_metric']=diff(pair[k][:,2:3],reference_metrics[TAIL[k]])
        for k in ('half0','half1'):
            ref=np.fromfile(case/proof['outputs'][k]['file'],'<f4').reshape(m3.OUTPUTS[k]);checks[k]=diff(pair[k],ref)
        # A controlled splice remains defined even if the whole-pair ORT schedule differs;
        # record this explicitly, do not mislabel it as the unsplit whole oracle.
        pair_exact=all(r['bit_exact'] for r in checks.values());dump(folder/'whole-pair-control.json',{'all_bit_exact':pair_exact,'checks':checks,'seconds_descriptive':time.monotonic()-start})
        f=session(fp32.promoted_bytes(str(mid.FUSION)));baseline_feeds=fusion_inputs(pair,flows,reference_metrics,fn);reference=run_named(f,baseline_feeds)['out'];del baseline_feeds;gc.collect()
        check(reference.shape==mid.OUT,'fusion shape');refpath=folder/'oracle-rgb.f32';reference.tofile(refpath);r={'oracle':rec(refpath),'whole_pair_control_bit_exact':pair_exact,'variants':{}}
        if not pair_exact:
            # Quantify whole-vs-spliced control using the ORIGINAL whole-pair motions.
            full_flows={k:np.ascontiguousarray(pair[k][:,:2]) for k in FLOW};full_metrics={TAIL[k]:np.ascontiguousarray(pair[k][:,2:3]) for k in TAIL}
            feeds=fusion_inputs(pair,full_flows,full_metrics,fn);whole=run_named(f,feeds)['out'];del feeds;gc.collect()
            r['whole_vs_spliced_control_rgb']=rgb_metrics(whole,reference);del whole,full_flows,full_metrics;gc.collect()
        order=[k for k in ('cpu-disable-all','ort-cuda-fp32','trt115-stock') if k in c['capture'][name]]
        for label in order:
            info=c['capture'][name][label]
            row={'mask_flips':info['flips'],'capture_sha256':info['file']['sha256'],'capture_scope':info['scope']}
            if not any(info['flips']):
                row['rgb_identical_by_input_identity']=True;row['rgb']=rgb_metrics(reference,reference);row['metric_outputs_identical']=True
            else:
                raw=np.fromfile(info['file']['path'],info['dtype']).reshape(m3.OUTPUTS[METRIC]);swapped=original.copy();swapped[:,12:14]=raw[:,12:14];del raw
                check(np.array_equal(swapped[:,:12],original[:,:12]) and [int(np.count_nonzero(swapped[:,i]!=original[:,i])) for i in (12,13)]==info['flips'],'only mask intervention')
                new=run_named(tail,{METRIC:swapped});del swapped
                row['metric_outputs']={k:diff(reference_metrics[k],v) for k,v in new.items()}
                feeds=fusion_inputs(pair,flows,new,fn);actual=run_named(f,feeds)['out'];del feeds,new;gc.collect()
                row['rgb']=rgb_metrics(reference,actual);p=folder/(label+'-rgb.f32');actual.tofile(p);row['rgb_output']=rec(p);del actual;gc.collect()
            dump(folder/(label+'.json'),row);r['variants'][label]=row
            print(name,label,'flips',row['mask_flips'],'RGB p99',row['rgb']['p99_abs'],'max',row['rgb']['max_abs'],flush=True)
        r['seconds_descriptive']=time.monotonic()-start;dump(folder/'summary.json',r);results[name]=r;del f,tail,pair,flows,reference,reference_metrics,original,x;gc.collect()
    dump(out/'summary.json',{'gpu':False,'complete':True,'results':results,'scope':'conditional mask-only RGB propagation, no M3 threshold changed, not product qualification'})


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--prepare',action='store_true');a.add_argument('--execute',action='store_true');a.add_argument('--out',type=Path);v=a.parse_args();c=preflight(v.prepare)
    if v.execute:check(v.out is not None,'new output');execute(v.out.resolve(),c)
    else:print('CPU PASS exact mask captures, MetricNet suffix, all 14 channels consumed; no GPU')
