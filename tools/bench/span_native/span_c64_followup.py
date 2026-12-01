"""SPAN 11.5, suite M1 : vrai bloc 4 HWC8 et deux ablations C64.

prepare-block CPU seul ; block/c64 sous verrou GPU externe, hors chronos concurrents.
Pas de changement du lecteur, pas de duplication des oracles RGB M1.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from gmflow_m3 import available, digest, raw_filename, require, run_cmd, write_json
from qualify_trt_linear import candidate_eligible, layout, metrics as feature_metrics, pack, unpack
from span_concat_m1 import RGB, contract as rgb_contract, metrics as rgb_metrics


SRC = (1,3,1080,1920)
RGB_OUT = (1,3,2160,3840)
FEATURE = (1,64,540,960)
X = '/block_3/Mul_output_0'
HEAD = '/block_4/act1_1/Relu_output_0'
GATE = '/block_4/Mul_output_0'
CASES = ('pair-0','pair-1')
FEATURE_GROUPS = tuple((c,c+1) for c in range(FEATURE[1]))
SOURCE_SHA = 'c19e468e8e8abcf78516d6e515f61f5aa09438cdbd16479ed76fb786cc4e4a9b'


def verify_m1(args, trt=None):
    m1 = args.m1
    ident = json.loads((m1/'identity.json').read_text())
    require((ident['height'],ident['width'],ident['builder_level'],ident['tiling_level'])==(1080,1920,5,3)
            and digest(args.model)==SOURCE_SHA and SOURCE_SHA in ident['files'].values(), 'M1 modèle/forme/preset différent')
    if trt is not None:
        require(digest(trt) in ident['files'].values(), 'trtexec différent du témoin M1')
    require(json.loads((m1/'decision.json').read_text())['extension_justified'] is False,'M1 non clôturé')
    rows = {}
    for name in CASES:
        case = m1/name
        inp,oracle = case/'input.f16',case/'oracle.f32'
        baseline = case/'baseline.json'
        require(inp.stat().st_size==math.prod(SRC)*2 and oracle.stat().st_size==math.prod(RGB_OUT)*4 and baseline.is_file(),
                f'preuves M1 {name} manquantes ; ne pas régénérer un autre témoin silencieusement')
        rows[name]={'input_sha256':digest(inp),'oracle_sha256':digest(oracle),'baseline_sha256':digest(baseline)}
    # La deuxième paire est la vraie entrée déjà signée par M1.
    require(rows['pair-1']['input_sha256'] in ident['files'].values(), 'vraie entrée M1 modifiée')
    return {'identity_sha256':digest(m1/'identity.json'),'cases':rows}


def extract_exact(source, inputs, outputs, shapes):
    """Découpe topologique ONNX, noms inchangés, poids source inchangés, formes fixes.`shapes` en NCHW."""
    import onnx
    from onnx import helper
    from onnx.utils import Extractor
    model = onnx.ModelProto(); model.CopyFrom(source)
    graph = model.graph
    known = {v.name:v for v in (*graph.input,*graph.output,*graph.value_info)}
    for name in (*inputs,*outputs):
        if name in shapes:
            info = helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT16,shapes[name])
            if name in known:
                known[name].CopyFrom(info)
            else:
                graph.value_info.append(info)
    result = Extractor(model).extract_model(list(inputs),list(outputs))
    onnx.checker.check_model(result)
    require([v.name for v in result.graph.input]==list(inputs) and [v.name for v in result.graph.output]==list(outputs),
            'frontières ONNX différentes')
    source_nodes = Counter(n.SerializeToString() for n in source.graph.node)
    source_weights = {w.name:w.SerializeToString() for w in source.graph.initializer}
    require(not (Counter(n.SerializeToString() for n in result.graph.node)-source_nodes)
            and all(w.name in source_weights and w.SerializeToString()==source_weights[w.name] for w in result.graph.initializer),
            'nœud ou poids modifié par extraction')
    return result


def block_models(source):
    shapes = {'input':SRC,X:FEATURE,HEAD:FEATURE,GATE:FEATURE}
    definitions = {'prefix':(['input'],[X]), 'whole':([X],[GATE]),
                   'head':([X],[HEAD]), 'tail':([X,HEAD],[GATE]), 'oracle':([X],[HEAD,GATE])}
    result = {name:extract_exact(source,*ends,shapes) for name,ends in definitions.items()}
    expected = {'whole':{'Conv':4,'Relu':2,'Add':1,'Tanh':1,'Mul':1},
                'head':{'Conv':2,'Relu':2},'tail':{'Conv':2,'Add':1,'Tanh':1,'Mul':1}}
    for name, counts in expected.items():
        nodes = result[name].graph.node
        require(dict(Counter(n.op_type for n in nodes))==counts and all(n.name.startswith('/block_4/') for n in nodes),
                f'{name}: découpe différente du vrai SPAN bloc4')
    return result


def session(model, threads, input_names, output_names):
    import fp32
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=threads
    options.inter_op_num_threads=1
    options.enable_cpu_mem_arena=False
    options.enable_mem_pattern=False
    sess=ort.InferenceSession(fp32.promote(model).SerializeToString(), options, providers=['CPUExecutionProvider'])
    require(sess.get_providers()==['CPUExecutionProvider']
            and [(x.name,x.type) for x in sess.get_inputs()]==[(n,'tensor(float)') for n in input_names]
            and [(x.name,x.type) for x in sess.get_outputs()]==[(n,'tensor(float)') for n in output_names], 'oracle ORT CPU FP32 non attesté')
    return sess


def prepare(args):
    import onnx
    import onnxruntime as ort
    receipt=verify_m1(args)
    available(args.out.parent,800*1024**2)
    args.out.mkdir()
    graphs=block_models(onnx.load(args.model))
    manifest={'m1':receipt,'model_sha256':SOURCE_SHA,'onnxruntime':ort.__version__,
              'provider':'CPUExecutionProvider','shape':list(FEATURE),'layout':'hwc8','models':{},'cases':{}}
    for name,model in graphs.items():
        path=args.out/f'{name}.onnx'; onnx.save(model,path)
        manifest['models'][name]=digest(path)
    prefix=session(graphs['prefix'],args.threads,['input'],[X])
    oracle=session(graphs['oracle'],args.threads,[X],[HEAD,GATE])
    for name in CASES:
        directory=args.out/name; directory.mkdir()
        image=np.fromfile(args.m1/name/'input.f16',dtype='<f2').reshape(SRC).astype(np.float32)
        x,=prefix.run([X],{'input':image})
        require(x.dtype==np.float32 and x.shape==FEATURE and np.isfinite(x).all(),'activation prefix FP32 invalide')
        half=x.astype('<f2')
        require(np.isfinite(half).all(),'activation FP16 non finie')
        path=directory/'x.hwc8.f16'; pack(half,'hwc8').tofile(path)
        row={'x_hwc8_sha256':digest(path)}
        y,z=oracle.run([HEAD,GATE],{X:half.astype(np.float32)})
        for role,value in (('head',y),('gate',z)):
            require(value.dtype==np.float32 and value.shape==FEATURE and np.isfinite(value).all(),f'oracle {role} non fini')
            path=directory/f'{role}.oracle.f32'; value.astype('<f4',copy=False).tofile(path)
            row[f'{role}_oracle_sha256']=digest(path)
        manifest['cases'][name]=row
        print('oracle CPU',name,flush=True)
        del image,x,half,y,z
    write_json(args.out/'manifest.json',manifest)


def verify_prepare(args):
    manifest=json.loads((args.prepared/'manifest.json').read_text())
    require(manifest['m1']==verify_m1(args,args.trtexec) and manifest['model_sha256']==SOURCE_SHA
            and manifest['shape']==list(FEATURE) and manifest['layout']=='hwc8' and manifest['provider']=='CPUExecutionProvider',
            'préparation CPU différente du M1 courant')
    require(set(manifest['models'])=={'prefix','whole','head','tail','oracle'} and set(manifest['cases'])==set(CASES),'préparation incomplète')
    for role,sha in manifest['models'].items():
        require(digest(args.prepared/f'{role}.onnx')==sha,f'graphe modifié {role}')
    for name,row in manifest['cases'].items():
        for filename,key,size in (('x.hwc8.f16','x_hwc8_sha256',2),('head.oracle.f32','head_oracle_sha256',4),('gate.oracle.f32','gate_oracle_sha256',4)):
            path=args.prepared/name/filename
            require(path.stat().st_size==math.prod(FEATURE)*size and digest(path)==row[key],f'preuve modifiée {name} {filename}')
    return manifest


def bindings_contract(report, in_names, out_name, ishape, oshape, fmt):
    io=json.loads(report.read_text())['I/O Tensors']
    expect={**{n:('Input',ishape) for n in in_names},out_name:('Output',oshape)}
    require(len(io)==len(expect) and {v['Name'] for v in io}==set(expect),'bindings non exhaustifs')
    for tensor in io:
        mode,shape=expect[tensor['Name']]
        require(tensor['IOMode']==mode and tensor['DataType']=='Half' and tuple(tensor['Dimensions'])==shape
                and tensor['Location']=='Device' and tensor['IsShapeInferenceIO'] is False
                and len(tensor['ProfileInfo'])==1 and layout(tensor)==fmt,
                f'contrat binding différent {tensor["Name"]}')
        if mode=='Input':
            require(all(tuple(tensor['ProfileInfo'][0].get(k,()))==shape for k in ('MinShape','OptShape','MaxShape')),
                    'profil d’entrée non fixe')
    return {n:[m,list(s),fmt] for n,(m,s) in expect.items()}


def inspect(report):
    document=json.loads(report.read_text())
    layers=document['Layers']
    return {'types':dict(Counter(x.get('LayerType') for x in layers)),
            'tactics':[(x.get('Name'),x.get('TacticName'),x.get('TacticValue')) for x in layers],
            'boundaries':[(x.get('Name'),[(t.get('Name'),t.get('Dimensions'),t.get('Strides'),t.get('Format')) for t in x.get('Inputs',[])],
                           [(t.get('Name'),t.get('Dimensions'),t.get('Strides'),t.get('Format')) for t in x.get('Outputs',[])]) for x in layers]}


def classify(got,base,groups):
    if base is None:
        return bool(not got['nonfinite'] and got['min_psnr_db']>=55 and len(got['psnr_per_role_db'])==len(groups))
    return candidate_eligible(got,base,55,groups)


def infer(args,plan,inputs,out_name,ishape,oshape,fmt,oracle_path,directory,base=None,save=None):
    directory.mkdir(parents=True)
    groups=FEATURE_GROUPS if fmt=='hwc8' else RGB
    with tempfile.TemporaryDirectory(dir=directory,prefix='raw-') as scratch:
        raw=Path(scratch)
        spec=','.join(f'{name}:{path}' for name,path in inputs.items())
        if any(':' in str(p) or ',' in str(p) for p in inputs.values()):
            raise RuntimeError('chemin d’entrée incompatible avec loadInputs')
        run_cmd([args.trtexec,f'--loadEngine={plan}',f'--loadInputs={spec}', '--warmUp=0','--duration=0',
                 '--iterations=1','--dumpRawBindingsToFile'],directory,'infer',cwd=scratch,timeout=600)
        wanted={raw_filename(name,'input',ishape) for name in inputs}|{raw_filename(out_name,'output',oshape)}
        require({p.name for p in raw.glob('*.raw')}==wanted,'dumps raw incomplets ou ambigus')
        for name,path in inputs.items():
            require(digest(raw/raw_filename(name,'input',ishape))==digest(path),f'entrée TRT modifiée {name}')
        output=raw/raw_filename(out_name,'output',oshape)
        require(output.stat().st_size==math.prod(oshape)*2,'taille FP16 sortie différente')
        actual=unpack(np.fromfile(output,dtype='<f2'),oshape,fmt)
        oracle=np.fromfile(oracle_path,dtype='<f4').reshape(oshape)
        got=feature_metrics(actual,oracle,groups) if fmt=='hwc8' else rgb_metrics(actual,oracle)
        got['eligible']=classify(got,base,groups)
        got['raw_sha256']=digest(output)
        got['bit_identical']=bool(base and got['raw_sha256']==base.get('raw_sha256'))
        if save:
            # Seule la sortie tête nécessaire au consommateur est conservée ; aucun dump dupliqué.
            shutil.move(output,save)
        write_json(directory/'metrics.json',got)
    return got


def build(args,model,directory,fmt,route=None):
    directory.mkdir(parents=True)
    plan,report=directory/'model.plan',directory/'layers.json'
    flags=[f'--setBuildRoute={route}'] if route else []
    run_cmd([args.trtexec,f'--onnx={model}','--builderOptimizationLevel=5','--tilingOptimizationLevel=3',
             f'--inputIOFormats={fmt}',f'--outputIOFormats={fmt}','--profilingVerbosity=detailed',*flags,
             f'--saveEngine={plan}',f'--exportLayerInfo={report}',f'--timingCacheFile={directory/"timing.cache"}',
             '--skipInference'],directory,'build',timeout=1800)
    require('TensorRT v110500' in (directory/'build.log').read_text() and plan.stat().st_size>0,'TRT 11.5 ou plan non attesté')
    write_json(directory/'inspection.json',inspect(report))
    return plan,report


def timing(args,plan,inputs,label,count):
    times=args.out/f'{label}.times.json'
    spec=','.join(f'{name}:{path}' for name,path in inputs.items())
    run_cmd([args.trtexec,f'--loadEngine={plan}',f'--loadInputs={spec}','--warmUp=1000','--duration=0',
             '--useCudaGraph','--noDataTransfers',f'--iterations={count}','--percentile=50,95,99',f'--exportTimes={times}'],args.out,label)
    values=np.asarray([row['computeMs'] for row in json.loads(times.read_text())])
    require(len(values)>=count and np.all(np.isfinite(values)&(values>0)),'chrono incomplet')
    p50,p95,p99=map(float,np.quantile(values,[.5,.95,.99]))
    return {'label':label,'count':len(values),'p50_ms':p50,'p95_ms':p95,'p99_ms':p99}


def assess_abba(rows):
    decisions=[]
    for name in CASES:
        require([r['variant'] for r in rows if r['case']==name]==['base','candidate','candidate','base'],'ordre ABBA invalide')
        base=[r for r in rows if r['case']==name and r['variant']=='base']
        candidate=[r for r in rows if r['case']==name and r['variant']=='candidate']
        require(len(base)==len(candidate)==2,'ABBA incomplet')
        a,b=([r['p50_ms'] for r in group] for group in (base,candidate))
        gain=float(1-np.median(b)/np.median(a))
        robust=gain>=.05 and min(a)>max(b)
        tails=all(np.median([r[k] for r in candidate])<=max(r[k] for r in base) for k in ('p95_ms','p99_ms'))
        decisions.append({'case':name,'gain':gain,'robust':bool(robust),'tails_ok':bool(tails)})
    return decisions


def abba(args,base,candidate,case_inputs,label):
    rows=[]
    for name in CASES:
        for i,variant in enumerate(('base','candidate','candidate','base'),1):
            row=timing(args,base if variant=='base' else candidate,case_inputs(name),f'{label}-{name}-{i}-{variant}',args.iterations)
            row.update(case=name,variant=variant)
            rows.append(row)
            write_json(args.out/f'{label}.abba.json',rows)
    return assess_abba(rows)


def qualify_variants(args,model,base_plan,base_report,base_metrics,case_inputs,oracle_path,shape_in,shape_out,fmt,out_name,variants):
    results=[]
    original=bindings_contract(base_report,list(case_inputs(CASES[0])),out_name,shape_in,shape_out,fmt)
    base_inspection=inspect(base_report)
    reference_time=timing(args,base_plan,case_inputs('pair-1'),'prescreen-base',100)
    for label,route in variants:
        directory=args.out/label
        row={'label':label,'route':route,'eligible':False}
        try:
            plan,report=build(args,model,directory,fmt,route)
            require(bindings_contract(report,list(case_inputs(CASES[0])),out_name,shape_in,shape_out,fmt)==original,'contrat changé')
            row['plan_sha256']=digest(plan)
            observed=inspect(report)
            row['tactics_changed']=observed['tactics']!=base_inspection['tactics']
            row['boundary_changed']=observed['boundaries']!=base_inspection['boundaries']
            comparisons={name:infer(args,plan,case_inputs(name),out_name,shape_in,shape_out,fmt,oracle_path(name),directory/name,
                                    base_metrics[name]) for name in CASES}
            row['eligible']=all(r['eligible'] for r in comparisons.values())
            if row['eligible']:
                row['prescreen']=timing(args,plan,case_inputs('pair-1'),f'prescreen-{label}',100)
                row['plan']=str(plan)
        except (RuntimeError,ValueError,OSError,KeyError,subprocess.SubprocessError) as exc:
            row.update(eligible=False,error=str(exc))
        results.append(row); write_json(args.out/'routes.json',results)
    admissible=[r for r in results if r['eligible']]
    best=min(admissible,key=lambda r:r['prescreen']['p50_ms']) if admissible else None
    decision={'best':best,'baseline_prescreen':reference_time,'robust_gain':False}
    if best and best['prescreen']['p50_ms']<.95*reference_time['p50_ms']:
        verdict=abba(args,base_plan,Path(best['plan']),case_inputs,'whole-abba')
        decision['abba']=verdict
        decision['robust_gain']=all(r['robust'] and r['tails_ok'] for r in verdict)
    else:
        decision['reason']='aucune route admissible avec gain présélection >=5%'
    write_json(args.out/'decision.json',decision)
    return decision


def block(args):
    manifest=verify_prepare(args)
    available(args.out.parent,350*1024**2)
    args.out.mkdir()
    write_json(args.out/'identity.json',{'prepared_sha256':digest(args.prepared/'manifest.json'),'trtexec_sha256':digest(args.trtexec),
                                        'm1':manifest['m1'],'shape':list(FEATURE),'format':'hwc8'})
    case_inputs=lambda name:{X:args.prepared/name/'x.hwc8.f16'}
    oracle_path=lambda name:args.prepared/name/'gate.oracle.f32'
    model=args.prepared/'whole.onnx'
    base,report=build(args,model,args.out/'baseline','hwc8')
    bindings_contract(report,[X],GATE,FEATURE,FEATURE,'hwc8')
    baseline={name:infer(args,base,case_inputs(name),GATE,FEATURE,FEATURE,'hwc8',oracle_path(name),args.out/'baseline'/name) for name in CASES}
    if not all(r['eligible'] for r in baseline.values()):
        write_json(args.out/'decision.json',{'robust_gain':False,'reason':'témoin vrai bloc rouge contre oracle FP32'})
        return
    variants=(('cost-off','-cask_fusion:cost=off'),('tactics40','-cask_fusion:num_tactics=40'))
    if not args.split_only:
        qualify_variants(args,model,base,report,baseline,case_inputs,oracle_path,FEATURE,FEATURE,'hwc8',GATE,variants)
    else:
        write_json(args.out/'decision.json',{'robust_gain':False,'reason':'split-only : aucune recherche de fusion demandée'})
    # Frontière précise C1+C2 puis C3/porte : deux vrais moteurs comme témoin de découpe, sans prétendre une fusion.
    head,head_report=build(args,args.prepared/'head.onnx',args.out/'split-head','hwc8')
    tail,tail_report=build(args,args.prepared/'tail.onnx',args.out/'split-tail','hwc8')
    bindings_contract(head_report,[X],HEAD,FEATURE,FEATURE,'hwc8')
    bindings_contract(tail_report,[X,HEAD],GATE,FEATURE,FEATURE,'hwc8')
    outcomes=[]
    for name in CASES:
        hdir=args.out/'split-head'/name
        hvalue=hdir/'head.hwc8.f16'
        h=infer(args,head,case_inputs(name),HEAD,FEATURE,FEATURE,'hwc8',args.prepared/name/'head.oracle.f32',hdir,save=hvalue)
        tail_inputs={**case_inputs(name),HEAD:hvalue}
        t=infer(args,tail,tail_inputs,GATE,FEATURE,FEATURE,'hwc8',oracle_path(name),args.out/'split-tail'/name,baseline[name])
        row={'case':name,'head_eligible':h['eligible'],'split_gate_eligible':t['eligible'],'actual_head_sha256':digest(hvalue)}
        outcomes.append(row)
    admissible=all(r['head_eligible'] and r['split_gate_eligible'] for r in outcomes)
    if admissible:
        for row in outcomes:
            name=row['case']
            tail_inputs={**case_inputs(name),HEAD:args.out/'split-head'/name/'head.hwc8.f16'}
            row['whole_separate']=timing(args,base,case_inputs(name),f'split-profile-{name}-whole',args.iterations)
            row['head_separate']=timing(args,head,case_inputs(name),f'split-profile-{name}-head',args.iterations)
            row['tail_separate']=timing(args,tail,tail_inputs,f'split-profile-{name}-tail',args.iterations)
    write_json(args.out/'split.json',{'cases':outcomes,'eligible_all':admissible,
                                     'scope':'chronos séparés, pas une latence de chaîne ni benchmark CUDA'})


def c64(args):
    receipt=verify_m1(args,args.trtexec)
    available(args.out.parent,160*1024**2)
    args.out.mkdir()
    base,report=args.m1/'baseline.plan',args.m1/'baseline.layers.json'
    rgb_contract(report,1080,1920)
    write_json(args.out/'identity.json',{'m1':receipt,'baseline_sha256':digest(base),'inspector_sha256':digest(report),
                                        'trtexec_sha256':digest(args.trtexec),'model_sha256':SOURCE_SHA})
    baseline={}
    for name in CASES:
        case=args.m1/name
        output=case/'baseline'/raw_filename('output','output',RGB_OUT)
        require(output.stat().st_size==math.prod(RGB_OUT)*2,'sortie brute témoin M1 manquante')
        actual=np.fromfile(output,dtype='<f2').reshape(RGB_OUT)
        oracle=np.fromfile(case/'oracle.f32',dtype='<f4').reshape(RGB_OUT)
        # Recalculer les métriques strictes sur les bruts M1 ; aucun nouveau plan/témoin, aucune copie.
        got=rgb_metrics(actual,oracle)
        recorded=json.loads((case/'baseline.json').read_text())
        require(got==recorded and classify(got,None,RGB),'métriques témoin M1 différentes ou rouges')
        got['raw_sha256']=digest(output); baseline[name]=got
    case_inputs=lambda name:{'input':args.m1/name/'input.f16'}
    oracle_path=lambda name:args.m1/name/'oracle.f32'
    qualify_variants(args,args.model,base,report,baseline,case_inputs,oracle_path,SRC,RGB_OUT,'chw','output',
                     (('global-tactics-off','-tactic:global_tactics=off'),('tiled-layout-off','-tactic:tiled_layout=off')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='mode',required=True)
    for mode in ('prepare-block','block','c64'):
        p=sub.add_parser(mode)
        for name in ('m1','model','out'):
            p.add_argument(f'--{name}',type=Path,required=True)
        if mode=='prepare-block': p.add_argument('--threads',type=int,default=4)
        else:
            p.add_argument('--trtexec',type=Path,required=True)
            p.add_argument('--iterations',type=int,default=300)
        if mode=='block':
            p.add_argument('--prepared',type=Path,required=True)
            p.add_argument('--split-only',action='store_true',help='seulement témoin entier et deux pièces, pas les knobs')
    args=parser.parse_args()
    for k,v in vars(args).items():
        if isinstance(v,Path): setattr(args,k,v.resolve())
    if args.out.exists() or not args.out.parent.is_dir(): parser.error('sortie neuve et parent existant attendus')
    if args.mode=='prepare-block':
        if not 1<=args.threads<=16: parser.error('1–16 threads CPU requis')
        prepare(args)
    else:
        if args.iterations<100: parser.error('100 mesures au minimum')
        (block if args.mode=='block' else c64)(args)


if __name__=='__main__':
    main()
