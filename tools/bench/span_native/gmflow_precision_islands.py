"""GMFlow M3 : îlots FP32 strictement typés, poids livrés inchangés.

audit/make : ONNX CPU statique, aucun ORT lourd. qualify : GPU exclusif, jamais de tuner/chrono.
Choisir une variante à la fois, conserver le rouge M3 et sa garde indépendante.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

from gmflow_m3 import (CASE_NAMES, MODEL_SHA256, OUTPUTS, available, contract, digest, eligible, inference, inspection,
                       raw_filename, require, run_cmd, verify_prepare, write_json)


F16,F32=TensorProto.FLOAT16,TensorProto.FLOAT
GLOBAL_ACC=('/flownet/MatMul_1','/flownet/Reshape_19','/flownet/Transpose_8','/flownet/Sub_2')
GLOBAL_SOFTMAX=('/flownet/Softmax',)
LOCAL_SOFTMAX=('/flownet/Softmax_1','/flownet/Unsqueeze_211','/flownet/Cast_59')
METRIC='/metricnet/Concat_30_output_0'
FLOW=tuple(k for k in OUTPUTS if k.startswith(('/Div','/Mul')))
HALF=('half0','half1')
BACKBONE=('/flownet/backbone/trident_conv/Conv_output_0','/flownet/backbone/trident_conv/Conv_1_output_0')
VARIANTS=('global-acc','global-softmax','global-local-softmax','metric-only','transformer-flow','flow-only','flow-metric','full-control','mha-core-half')
PREFIX='__m3_precision__'


def types(model):
    typed=onnx.shape_inference.infer_shapes(model,strict_mode=True,check_type=True)
    graph=typed.graph
    result={v.name:v.type.tensor_type.elem_type for v in (*graph.input,*graph.output,*graph.value_info)}
    result.update({t.name:t.data_type for t in graph.initializer})
    missing=[v for n in graph.node for v in (*n.input,*n.output) if v and (v not in result or not result[v])]
    require(not missing,f'typage incomplet : {missing[:8]}')
    return result


def boundaries(model):
    graph=model.graph
    return {v.name:(v.type.tensor_type.elem_type,tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
                    if v.type.tensor_type.HasField('shape') else None)
            for v in (*graph.input,*graph.output)}


def ancestors(model, ends, stops=()):
    producer={v:n.name for n in model.graph.node for v in n.output if v}
    nodes={n.name:n for n in model.graph.node}
    require(len(nodes)==len(model.graph.node) and all(nodes),'noms ONNX non uniques')
    todo=list(ends); selected=set(); seen=set(stops)
    while todo:
        edge=todo.pop()
        if edge in seen: continue
        seen.add(edge)
        node=producer.get(edge)
        if node and node not in selected:
            selected.add(node);todo.extend(nodes[node].input)
    return selected


def mha_core_half_nodes(model, expected=24):
    """Laisser seulement le score, le scale/masque, Softmax et P·V half pour préserver le motif MHA.

    Les projections et le reste du flot/MetricNet sont candidats FP32. Le motif n'impose aucune tactique
    au compilateur : l'Inspector reste indispensable pour constater effectivement les MHA.
    """
    nodes={n.name:n for n in model.graph.node}
    softmaxes=[n for n in model.graph.node if n.op_type=='Softmax' and
               n.name.startswith('/flownet/transformer/layers.') and
               n.name.endswith(('/self_attn/Softmax','/self_attn_1/Softmax',
                                '/cross_attn_ffn/Softmax','/cross_attn_ffn_1/Softmax'))]
    require(len(softmaxes)==expected,'nombre de motifs MHA ONNX inattendu')
    retained=set()
    for softmax in softmaxes:
        prefix=softmax.name.rsplit('/',1)[0]
        score,scale,value=(nodes[prefix+'/'+name] for name in ('MatMul','Div_6','MatMul_1'))
        mask=nodes.get(prefix+'/Add_12')
        require(score.op_type==value.op_type=='MatMul' and scale.op_type=='Div' and
                scale.input[0]==score.output[0] and value.input[0]==softmax.output[0], 'motif MHA déformé')
        if mask is not None:
            require(mask.op_type=='Add' and mask.input[0]==scale.output[0] and softmax.input[0]==mask.output[0],
                    'masque MHA déformé')
            retained.add(mask.name)
        else:
            require(softmax.input[0]==scale.output[0],'Softmax MHA déformé')
        retained.update(n.name for n in (score,scale,softmax,value))
    return retained


def selection(model,variant):
    if variant=='mha-core-half':
        return {n.name for n in model.graph.node}-mha_core_half_nodes(model)
    metric=ancestors(model,[METRIC],(*HALF,'/Div_1_output_0','/Div_2_output_0'))
    flow=ancestors(model,FLOW,HALF)
    transformer=ancestors(model,FLOW,(*HALF,*BACKBONE))
    variants={'global-acc':set(GLOBAL_ACC), 'global-softmax':set((*GLOBAL_ACC,*GLOBAL_SOFTMAX)),
              'global-local-softmax':set((*GLOBAL_ACC,*GLOBAL_SOFTMAX,*LOCAL_SOFTMAX)),
              'metric-only':metric,'transformer-flow':transformer,'flow-only':flow,'flow-metric':flow|metric,
              'full-control':{n.name for n in model.graph.node}}
    chosen=variants[variant]
    require(chosen and chosen<={n.name for n in model.graph.node},'îlot absent ou vide')
    return chosen


def widen(tensor):
    if tensor.data_type==F16:
        # Les mots FP16 livrés sont exactement représentables en FP32 ; pas de nouveaux poids.
        tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float32),tensor.name))


def rewrite(source,chosen):
    """Promouvoir uniquement le calcul sélectionné ; conserver les valeurs FP16 aux frontières externes.

    Les poids d'origine restent byte-identiques. Une instruction Cast FP32 au lecteur des poids sélectionnés
    remplace une modification/promotion de l'initialiseur partagé. Les masques restent bool/int.
    """
    original_types=types(source)
    old=source.graph
    names={n.name for n in old.node}
    require(len(names)==len(old.node) and all(names) and chosen and chosen<=names,'sélection ONNX invalide')
    require(not any(n.startswith(PREFIX) for n in (*names,*original_types)),'préfixe de réécriture déjà présent')
    external={v.name for v in old.output}
    consumer={}
    for n in old.node:
        if n.name not in chosen:
            for value in n.input:
                consumer.setdefault(value,[]).append(n.name)
    result=onnx.ModelProto(); result.CopyFrom(source)
    graph=result.graph
    del graph.node[:];del graph.value_info[:]
    promoted={}; up={}; raised=[]; lowered=[]; rewritten=[]
    serial=0
    def unique():
        nonlocal serial
        serial+=1
        return f'{PREFIX}{serial}'
    def cast(value,dest,target):
        graph.node.append(helper.make_node('Cast',[value],[dest],name=unique(),to=target))
    def float_input(edge):
        if not edge or original_types[edge]!=F16:
            return edge
        if edge in promoted: return promoted[edge]
        if edge not in up:
            name=unique();cast(edge,name,F32);up[edge]=name;raised.append(edge)
        return up[edge]
    for base in old.node:
        n=onnx.NodeProto();n.CopyFrom(base)
        if n.name not in chosen:
            graph.node.append(n);continue
        require(not any(a.type in (onnx.AttributeProto.GRAPH,onnx.AttributeProto.GRAPHS,
                                    onnx.AttributeProto.SPARSE_TENSOR,onnx.AttributeProto.SPARSE_TENSORS) for a in n.attribute),
                f'îlot avec sous-graphe/constante sparse non pris en charge : {n.name}')
        for i,value in enumerate(base.input): n.input[i]=float_input(value)
        for a in n.attribute:
            if n.op_type=='Cast' and a.name=='to' and a.i==F16: a.i=F32
            if a.type==onnx.AttributeProto.TENSOR: widen(a.t)
            elif a.type==onnx.AttributeProto.TENSORS:
                for t in a.tensors: widen(t)
        restore=[]
        for i,value in enumerate(base.output):
            if value and original_types[value]==F16:
                name=unique();promoted[value]=name;n.output[i]=name
                if value in external or consumer.get(value): restore.append((name,value))
        graph.node.append(n)
        for fp32,original in restore:
            cast(fp32,original,F16);lowered.append(original)
        if n.SerializeToString()!=base.SerializeToString():rewritten.append(n.name)
    onnx.checker.check_model(result)
    got_types=types(result)
    require(boundaries(result)==boundaries(source),'frontières externes modifiées')
    require(all(got_types.get(v)==F32 for v in promoted.values()) and all(got_types.get(v)==F16 for v in lowered),
            'points FP32/FP16 de frontière non attestés')
    require(all(got_types.get(v)==t for v,t in original_types.items() if t not in (F16,F32)),
            'type discret/forme modifié')
    old_weights={t.name:t.SerializeToString() for t in old.initializer}
    require({t.name:t.SerializeToString() for t in graph.initializer}==old_weights,'poids ONNX modifiés')
    originals={n.name:n for n in old.node}
    require(all(n.SerializeToString()==originals[n.name].SerializeToString() for n in graph.node if n.name in names-chosen),
            'nœud hors îlot modifié')
    receipt={'selected_nodes':len(chosen),'rewritten_nodes':len(rewritten),'promoted_edges':len(promoted),
             'upcasts':raised,'downcasts':lowered,'selected_ops':dict(Counter(n.op_type for n in old.node if n.name in chosen)),
             'weight_bytes_identical':True,'untouched_nodes_identical':True,'discrete_types_identical':True}
    return result,receipt


def original_model(path):
    require(digest(path)==MODEL_SHA256,'dérivé GMFlow différent du M3 original')
    model=onnx.load(path,load_external_data=False)
    declared=boundaries(model)
    require(declared.get('frames')==(F16,(1,6,1152,1920)) and set(declared)=={'frames',*OUTPUTS}
            and all(declared[name] in ((F16,shape),(F16,None)) for name,shape in OUTPUTS.items()),'contrat M3 original différent')
    # Le dérivé livré ne déclare pas les dimensions de ses sorties ; M3 les a attestées par ORT et
    # Inspector. Pour ONNX checker de la variante mixte, renseigner uniquement ces métadonnées fixes.
    for output in model.graph.output:
        if not output.type.tensor_type.HasField('shape'):
            for d in OUTPUTS[output.name]:output.type.tensor_type.shape.dim.add().dim_value=d
    return model


def audit(args):
    import fp32
    source=original_model(args.model)
    src_types=types(source)
    reference=fp32.promote(source)
    ref_types=types(reference)
    # La promotion de référence doit conserver le graphe, le contrôle et les poids numériques exacts.
    require([(n.name,n.domain,n.op_type,list(n.input),list(n.output)) for n in source.graph.node]==
            [(n.name,n.domain,n.op_type,list(n.input),list(n.output)) for n in reference.graph.node], 'oracle change la topologie')
    require(all(ref_types[v]==t for v,t in src_types.items() if t not in (F16,F32)), 'oracle change un type discret')
    require(all(ref_types[v]==F32 for v,t in src_types.items() if t in (F16,F32)),'oracle n’est pas entièrement float32')
    old={t.name:t for t in source.graph.initializer}
    require(set(old)=={t.name for t in reference.graph.initializer},'initialiseurs oracle supprimés/ajoutés')
    for t in reference.graph.initializer:
        o=old[t.name]
        if o.data_type==F16:
            require(t.data_type==F32 and np.array_equal(numpy_helper.to_array(o).astype(np.float32),numpy_helper.to_array(t)), 'poids oracle diffèrent')
        else: require(o.SerializeToString()==t.SerializeToString(),'initialiseur oracle modifié hors FP16')
    # Les attributs ne peuvent changer que par widening exact d'un tenseur FP16 ou Cast vers FP16.
    attr_changes=Counter()
    for left,right in zip(source.graph.node,reference.graph.node,strict=True):
        for a,b in zip(left.attribute,right.attribute,strict=True):
            if a.SerializeToString()==b.SerializeToString(): continue
            if left.op_type=='Cast' and a.name==b.name=='to' and a.i==F16 and b.i==F32:
                attr_changes['cast_fp16_to_fp32']+=1;continue
            if a.type==b.type==onnx.AttributeProto.TENSOR and a.t.data_type==F16 and b.t.data_type==F32:
                require(np.array_equal(numpy_helper.to_array(a.t).astype(np.float32),numpy_helper.to_array(b.t)),'constante oracle modifiée')
                attr_changes['tensor_widen']+=1;continue
            if a.type==b.type==onnx.AttributeProto.TENSORS:
                for ta,tb in zip(a.tensors,b.tensors,strict=True):
                    require(ta.SerializeToString()==tb.SerializeToString() or
                            (ta.data_type==F16 and tb.data_type==F32 and np.array_equal(numpy_helper.to_array(ta).astype(np.float32),numpy_helper.to_array(tb))),
                            'tensors oracle modifiés')
                attr_changes['tensors_widen']+=1;continue
            raise RuntimeError(f'attribut oracle différent : {left.name} {a.name}')
    inspect_names=set((*GLOBAL_ACC,*GLOBAL_SOFTMAX,*LOCAL_SOFTMAX,'/flownet/MatMul_2','/flownet/Sub_7','/flownet/Cast_60',
                       '/metricnet/Greater','/metricnet/Greater_1','/metricnet/Cast_36','/metricnet/Cast_37'))
    sensitive=[]
    for n in source.graph.node:
        if n.name in inspect_names or n.op_type=='GridSample':
            sensitive.append({'name':n.name,'op':n.op_type,'inputs':[(v,src_types[v]) for v in n.input if v],
                              'outputs':[(v,src_types[v]) for v in n.output if v]})
    output={'model_sha256':MODEL_SHA256,'nodes':len(source.graph.node),'types':dict(Counter(src_types.values())),
            'oracle_contract':'topologie, types discrets, poids et constantes exacts ; arrondis FP16 volontairement supprimés',
            'oracle_attribute_changes':dict(attr_changes),'sensitive':sensitive,
            'variants':{v:len(selection(source,v)) for v in VARIANTS}}
    write_json(args.out,output);print(json.dumps(output,ensure_ascii=False))


def make(args):
    source=original_model(args.model)
    chosen=selection(source,args.variant)
    changed,receipt=rewrite(source,chosen)
    if args.variant=='mha-core-half':
        retained=mha_core_half_nodes(source)
        original_types,changed_types=types(source),types(changed)
        edges={v for n in source.graph.node if n.name in retained for v in (*n.input,*n.output) if v}
        require(all(original_types.get(v)==changed_types.get(v) for v in edges),'type de cœur MHA modifié')
        receipt.update(mha_core_nodes=len(retained),mha_core_unchanged=True,
                       mha_core_types=dict(Counter(original_types[v] for v in edges)))
    args.out.mkdir()
    path=args.out/'model.onnx';onnx.save(changed,path)
    receipt.update(variant=args.variant,original_sha256=MODEL_SHA256,model_sha256=digest(path),
                   selected_names_sha256=hashlib.sha256('\n'.join(sorted(chosen)).encode()).hexdigest())
    write_json(args.out/'manifest.json',receipt)
    print(args.variant,receipt['selected_nodes'],'nœuds,',receipt['promoted_edges'],'edges FP32,',len(receipt['upcasts']),len(receipt['downcasts']),'casts',flush=True)


def precision_flags(variant):
    # Les îlots locaux gardent le réglage de construction du témoin pour isoler leur effet.
    # Le contrôle FP32 entier doit exclure TF32, sinon un échec ne réfute pas l'oracle.
    return ['--noTF32'] if variant in ('full-control','mha-core-half') else []


def qualify(args):
    # Le modèle original reste celui de l'oracle M3 ; le modèle mixte est un challenger distinct.
    verify_prepare(args)
    manifest=json.loads((args.variant_dir/'manifest.json').read_text())
    variant_model=args.variant_dir/'model.onnx'
    require(manifest['variant'] in VARIANTS and manifest['original_sha256']==MODEL_SHA256 and manifest['model_sha256']==digest(variant_model)
            and manifest['weight_bytes_identical'] and manifest['untouched_nodes_identical'] and manifest['discrete_types_identical'], 'challenger non attesté')
    source=original_model(args.model)
    require(boundaries(onnx.load(variant_model))==boundaries(source),'frontières challenger différentes')
    available(args.out.parent,350*1024**2);args.out.mkdir()
    flags=precision_flags(manifest['variant'])
    identity={'model_sha256':manifest['model_sha256'],'original_sha256':MODEL_SHA256,'variant':manifest['variant'],
              'trtexec_sha256':digest(args.trtexec),'oracle_manifest_sha256':digest(args.prepared/'manifest.json'),
              'precision_flags':flags}
    write_json(args.out/'identity.json',identity)
    plan,report=args.out/'model.plan',args.out/'layers.json'
    run_cmd([args.trtexec,f'--onnx={variant_model}','--builderOptimizationLevel=5','--tilingOptimizationLevel=3',
             '--inputIOFormats=chw','--outputIOFormats=chw','--profilingVerbosity=detailed',f'--saveEngine={plan}',
             f'--exportLayerInfo={report}',f'--timingCacheFile={args.out/"timing.cache"}',*flags,'--skipInference'],args.out,'build',timeout=3600)
    require('TensorRT v110500' in (args.out/'build.log').read_text(),'TRT 11.5 non attesté')
    doc=json.loads(report.read_text());contract(doc);write_json(args.out/'inspection.json',inspection(doc))
    rows={}
    for name in CASE_NAMES:
        base=json.loads((args.baseline/name/'metrics.json').read_text())
        directory=args.out/name
        # Garder le dump le temps de vérifier explicitement les deux masques binaires, puis retirer seulement
        # ces copies nouvelles. L'oracle, le plan, les journaux et SHA des sorties restent archivés.
        got=inference(args,plan,name,directory)
        for role,value in got.items():
            value['eligible']=eligible(value,base[role],role)
            value['bit_identical_to_baseline']=value['sha256_raw']==base[role]['sha256_raw']
        rows[name]=got
        raw=directory/raw_filename(METRIC,'output',OUTPUTS[METRIC])
        mask_actual=np.memmap(raw,dtype='<f2',mode='r',shape=OUTPUTS[METRIC])
        mask_oracle=np.memmap(args.prepared/name/'oracle-00.f32',dtype='<f4',mode='r',shape=OUTPUTS[METRIC])
        masks=mask_stats(mask_actual,mask_oracle)
        del mask_actual,mask_oracle
        write_json(directory/'metrics.json',got)
        write_json(directory/'masks.json',masks)
        require(all(m['actual_nonbinary']==0 and m['oracle_nonbinary']==0 for m in masks),'canaux de masque non binaires')
        for role,shape in OUTPUTS.items(): (directory/raw_filename(role,'output',shape)).unlink()
    failures=[(case,role) for case,metrics in rows.items() for role,value in metrics.items() if not value['eligible']]
    write_json(args.out/'decision.json',{'eligible':not failures,'failures':failures,'scope':'seule parité M3, aucun chrono/tuner/promotion'})


def mask_stats(actual,reference):
    require(actual.shape==reference.shape and actual.ndim==4 and actual.shape[1]==14,'forme MetricNet incompatible')
    result=[]
    for c in (12,13):
        a,b=actual[:,c],reference[:,c]
        result.append({'channel':c,'pixels':a.size,'flips':int(np.count_nonzero(a!=b)),
                       'actual_nonbinary':int(np.count_nonzero((a!=0)&(a!=1))),
                       'oracle_nonbinary':int(np.count_nonzero((b!=0)&(b!=1)))})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='mode',required=True)
    for mode in ('audit','make','qualify'):
        p=sub.add_parser(mode)
        for name in ('model','out'):
            p.add_argument(f'--{name}',type=Path,required=True)
        if mode=='make':p.add_argument('--variant',choices=VARIANTS,required=True)
        if mode=='qualify':
            for name in ('variant-dir','prepared','baseline','trtexec'):
                p.add_argument(f'--{name}',type=Path,required=True)
    args=parser.parse_args()
    for key,value in vars(args).items():
        if isinstance(value,Path):setattr(args,key,value.resolve())
    if args.out.exists() or not args.out.parent.is_dir():parser.error('sortie neuve attendue')
    {'audit':audit,'make':make,'qualify':qualify}[args.mode](args)


if __name__=='__main__':main()
