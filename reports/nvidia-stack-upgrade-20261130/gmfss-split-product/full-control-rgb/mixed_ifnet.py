"""Private standalone mixed-binding IFNet, exact old full-f32 body and F32 half0/1.

Default CPU prepare; optional GPU only by parent reservation, one build, three quality captures.
No timing, no production or M3 change. Independent oracle outputs are archived as FP16.
"""
import argparse,collections,copy,math,os,resource,shutil,subprocess,sys
from pathlib import Path
import numpy as np
import probe as p

SRC=p.HERE.parent/'precise-ifnet-cpu/full-f32.onnx'
SRC_SHA='796bcaf98e0d3fa5b0cff301c45420a1449aeab470f10439867b617d3fd57863'
MID='/ifnet/Add_16_output_0';SHAPE=(1,3,576,960);TP=p.mask.onnx.TensorProto
OUT=p.HERE/'mixed-ifnet-cpu';CAP=300_000_000;PLAN_CAP=225_000_000
TYPE={'half0':('Float',SHAPE),'half1':('Float',SHAPE),'time':('Half',(1,1,1,1)),MID:('Half',SHAPE)}


def build_variant():
    p.check(p.sha(SRC)==SRC_SHA,'full-f32 source identity');m=p.mask.onnx.load(SRC);g=m.graph
    original=list(g.node);removed={}
    for i,name in enumerate(('half0','half1')):
        n=original[i];tag=f'__kirari_in32_{i}'
        p.check(n.op_type=='Cast' and n.name==tag and list(n.input)==[name] and list(n.output)==[tag] and len(n.attribute)==1 and n.attribute[0].name=='to' and n.attribute[0].i==TP.FLOAT,'unexpected old input cast')
        p.check(g.input[i].name==name and g.input[i].type.tensor_type.elem_type==TP.FLOAT16,'unexpected old input')
        g.input[i].type.tensor_type.elem_type=TP.FLOAT;removed[tag]=name
    keep=[];replaces=0
    for n in original[2:]:
        clone=copy.deepcopy(n)
        for i,k in enumerate(clone.input):
            if k in removed:clone.input[i]=removed[k];replaces+=1
        keep.append(clone)
    del g.node[:];g.node.extend(keep)
    for value in list(g.value_info):
        if value.name in removed:g.value_info.remove(value)
    p.check(replaces>0 and len(g.node)==len(original)-2 and len(g.initializer)==len(p.mask.onnx.load(SRC).graph.initializer),'structure changed')
    p.mask.onnx.checker.check_model(m,full_check=True)
    inferred=p.mask.onnx.shape_inference.infer_shapes(m,check_type=True,strict_mode=True)
    def ports(values):return {v.name:(v.type.tensor_type.elem_type,tuple(q.dim_value for q in v.type.tensor_type.shape.dim)) for v in values}
    want={k:(TP.FLOAT if ty=='Float' else TP.FLOAT16,shape) for k,(ty,shape) in TYPE.items()}
    p.check(ports([*inferred.graph.input,*inferred.graph.output])==want,'mixed shape/types')
    original_weights={v.name:v.SerializeToString() for v in p.mask.onnx.load(SRC).graph.initializer}
    p.check({v.name:v.SerializeToString() for v in g.initializer}==original_weights,'weight bytes changed')
    return m,{'source_sha':SRC_SHA,'weights_exact_bytes':len(original_weights),'removed_casts':removed,'rewired_input_references':replaces,'before_nodes':len(original),'after_nodes':len(keep),'ports':TYPE}


def cpu():
    p.check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not OUT.exists(),'fresh CPU-only output')
    manifest,_=p.preflight();m,receipt=build_variant();OUT.mkdir();model=OUT/'mixed.ifnet.onnx';model.write_bytes(m.SerializeToString())
    p.check(model.stat().st_size<35_000_000,'CPU cap')
    full=p.mask.fp32.promote(p.mask.onnx.load(p.mid.FUSION))
    if not any(v.name==MID for v in full.graph.value_info):full.graph.value_info.append(p.mask.onnx.helper.make_tensor_value_info(MID,TP.FLOAT,SHAPE))
    oracle=p.mask.onnx.utils.Extractor(full).extract_model(['half0','half1','time'],[MID]);p.mask.onnx.checker.check_model(oracle)
    s=p.mask.session(m.SerializeToString());r=p.mask.session(oracle.SerializeToString());rows={}
    time=np.full((1,1,1,1),.5,np.float16);time.tofile(OUT/'time.f16')
    for name in p.CASES:
        inputs={k:np.fromfile(p.CPU/name/manifest['cases'][name]['outputs'][k]['file'],'<f4').reshape(SHAPE) for k in ('half0','half1')}
        expected,=r.run(None,{**inputs,'time':time.astype(np.float32)});actual,=s.run(None,{**inputs,'time':time})
        p.check(expected.dtype==np.float32 and actual.dtype==np.float16 and actual.shape==expected.shape==SHAPE and np.isfinite(actual).all() and np.isfinite(expected).all(),'CPU output contract')
        rounded=expected.astype('<f2');p.check(np.array_equal(rounded.view('<u2'),actual.view('<u2')),'CPU mixed vs independent rounded oracle not bit-exact: '+name)
        file=OUT/(name+'.oracle.f16');rounded.tofile(file)
        rows[name]={'bit_exact_cpu_mixed_vs_independent_rounded':True,'oracle_unrounded_sha':p.mask.arr_sha(expected),'oracle_rounded_sha':p.sha(file),'boundary_fp16':p.mask.diff(expected,rounded.astype(np.float32))}
        print(name,'CPU mixed bit exact',flush=True)
    receipt.update(model_sha=p.sha(model),model_bytes=model.stat().st_size,oracle_fusion_source_sha=p.mid.FUSION_SHA,
                   cases=rows,bytes=sum(q.stat().st_size for q in OUT.iterdir()),gpu=False,
                   future_plan_cap_bytes=PLAN_CAP,artifact_cap_bytes=CAP,scope='independent IFNet oracle, no M3 or final-product eligibility change')
    p.check(receipt['bytes']<100_000_000,'CPU cap');p.dump(OUT/'receipt.json',receipt)


def inspect(path):
    d=p.load(path);t=d['I/O Tensors'];seen={}
    for v in t:
        k=v['Name'];p.check(k in TYPE and k not in seen,'binding name')
        kind,shape=TYPE[k];wanted='Output' if k==MID else 'Input'
        p.check(v['DataType']==kind and tuple(v['Dimensions'])==shape and v['IOMode']==wanted and v['Location']=='Device' and not v['IsShapeInferenceIO'] and len(v['ProfileInfo'])==1 and 'kLINEAR' in v['ProfileInfo'][0]['Format'],'binding contract '+k)
        if wanted=='Input':p.check(all(tuple(v['ProfileInfo'][0].get(a,()))==shape for a in ('MinShape','OptShape','MaxShape')),'static input')
        seen[k]={'dtype':kind,'shape':shape,'mode':wanted}
    p.check(set(seen)==set(TYPE),'four bindings')
    layers=d['Layers'];weights=[r['Weights']['Type'] for r in layers if r.get('ParameterType')=='Convolution' and 'Weights' in r]
    p.check(weights and all(w=='Float' for w in weights) and not any('tf32' in r.get('TacticName','').lower() for r in layers),'float conv / noTF32')
    return {'bindings':seen,'layers':len(layers),'conv_weight_types':dict(collections.Counter(weights)),'explicit_tf32_tactics':0}


def gpu(work):
    p.check(work.parent==p.HERE and not work.exists() and shutil.disk_usage(work.parent).free>3*1024**3,'fresh private GPU scratch, >3GiB free')
    p.preflight();receipt=p.load(OUT/'receipt.json');model=OUT/'mixed.ifnet.onnx';p.check(p.sha(model)==receipt['model_sha'],'model identity')
    split=p.split;identities=split.runtime_identity();manifest=p.load(p.CPU/'manifest.json')
    p.check(sum(q.stat().st_size for q in OUT.iterdir())+PLAN_CAP+35_000_000<CAP,'combined budget');work.mkdir()
    plan=work/'mixed.plan';layers=work/'build.layers.json'
    args=[str(split.RUNTIME/'trtexec'),f'--onnx={model}','--device=0','--stronglyTyped','--skipInference','--builderOptimizationLevel=3','--tilingOptimizationLevel=0','--noCompilationCache','--profilingVerbosity=detailed','--inputIOFormats=chw,chw,chw','--outputIOFormats=chw','--noTF32',f'--saveEngine={plan}',f'--exportLayerInfo={layers}']
    p.dump(work/'build.argv.json',args)
    def run(folder,label,argv,timeout):
        e=dict(os.environ,LD_LIBRARY_PATH=f'{split.RUNTIME}:{split.CUDART.parent}',CUDA_VISIBLE_DEVICES='0',CUDA_CACHE_DISABLE='1',HOME=str(folder),XDG_CACHE_HOME=str(folder),LD_DEBUG='libs',LD_DEBUG_OUTPUT=str(folder/(label+'.loader')))
        for k in ('LD_PRELOAD','LD_AUDIT'):e.pop(k,None)
        def limits():resource.setrlimit(resource.RLIMIT_FSIZE,(PLAN_CAP,PLAN_CAP));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        with (folder/(label+'.log')).open('x') as log:subprocess.run(argv,cwd=folder,env=e,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=timeout,preexec_fn=limits)
        loaded=[line.split('calling init:',1)[1].strip() for f in folder.glob(label+'.loader.*') for line in f.read_text(errors='replace').splitlines() if 'calling init:' in line and line.strip().endswith('/libnvinfer.so.11')]
        p.check(loaded==[str(split.RUNTIME/'libnvinfer.so.11')],'runtime loaded mismatch')
    def budget():p.check(sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())+sum(q.stat().st_size for q in work.rglob('*') if q.is_file())<CAP,'artifact cap')
    results={}
    with split.gpu_lock(quiet=False):
        p.graphics_preflight(work);run(work,'build',args,240);p.check(0<plan.stat().st_size<=PLAN_CAP,'plan budget');budget()
        info=inspect(layers);p.dump(work/'plan.json',{'plan_sha':p.sha(plan),'plan_bytes':plan.stat().st_size,'inspector':info,'runtime':{str(k):v for k,v in identities.items()}})
        for name in p.CASES:
            folder=work/name;folder.mkdir();paths={k:p.CPU/name/manifest['cases'][name]['outputs'][k]['file'] for k in ('half0','half1')};paths['time']=OUT/'time.f16'
            cmd=[str(split.RUNTIME/'trtexec'),f'--loadEngine={plan}','--loadInputs='+','.join(f'{k}:{v}' for k,v in paths.items()),'--warmUp=0','--duration=0','--iterations=1','--dumpRawBindingsToFile',f'--exportLayerInfo={folder/"infer.layers.json"}']
            p.dump(folder/'infer.argv.json',cmd);run(folder,'infer',cmd,60);report=inspect(folder/'infer.layers.json');p.check(report==info,'Inspector build/read differs')
            raw=list(folder.glob('*.raw'));outputs=[q for q in raw if '.output.' in q.name];inputs=[q for q in raw if '.input.' in q.name]
            p.check(len(outputs)==1 and len(inputs)==3 and outputs[0].stat().st_size==math.prod(SHAPE)*2,'raw contract')
            for role,path in paths.items():
                found=[q for q in inputs if q.name.startswith(role+'.input.')];p.check(len(found)==1 and p.sha(found[0])==p.sha(path),'input bytes changed');found[0].unlink()
            actual=np.fromfile(outputs[0],'<f2').reshape(SHAPE);reference=np.fromfile(OUT/(name+'.oracle.f16'),'<f2').reshape(SHAPE)
            p.check(p.sha(OUT/(name+'.oracle.f16'))==receipt['cases'][name]['oracle_rounded_sha'] and np.isfinite(actual).all(),'oracle/nonfinite')
            row={'bit_exact':bool(np.array_equal(actual.view('<u2'),reference.view('<u2'))),'comparison_to_rounded_independent':p.mask.diff(reference.astype(np.float32),actual.astype(np.float32)),'raw_sha':p.sha(outputs[0])}
            results[name]=row;p.dump(folder/'quality.json',row);budget()
            # Conservative experiment stop; the old final fusion guard is still
            # independently required, not replaced by this stricter local check.
            if not row['bit_exact']:break
    p.dump(work/'decision.json',{'complete':len(results)==len(p.CASES) and all(v['bit_exact'] for v in results.values()),'results':results,'scope':'standalone exact rounded IFNet diagnostic only, no timing, no M3 or final-product promotion'})


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--gpu',type=Path);v=a.parse_args()
    if v.gpu:gpu(v.gpu.resolve())
    else:cpu()
