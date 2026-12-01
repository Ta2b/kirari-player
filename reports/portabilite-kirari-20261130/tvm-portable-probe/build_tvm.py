#!/usr/bin/env python3
"""Fixed real ONNX TemporalFix B2, TVM Relax import and default codegen; CPU-only build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
WORK=ROOT/'build/chantier-nvidia/tvm-portable-probe'
SOURCE=ROOT/'reports/tfix-libaji033-20261130/partitions-half-derive/bloc2-batch1.onnx'
SOURCE_SHA='99aae9393d94449987e71546d24d66c7c0c030e4e060476d0bb80113cad3b601'
INPUT='/aligner/blocks.2/Concat_output_0';SHAPE=(1,26,270,480)
OUTPUT_SHAPE=(1,11,68,120)


def digest(path):
    with path.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()


def check(ok,why):
    if not ok:raise RuntimeError(why)


def rename_tensor_ids(model):
    """Lexical renaming only; prove the inverse restores the serialized original."""
    import onnx
    original=model.SerializeToString()
    names=set()
    graph=model.graph
    check(all(a.type not in (onnx.AttributeProto.GRAPH,onnx.AttributeProto.GRAPHS) for n in graph.node for a in n.attribute),
          'sous-graphe ONNX hors contrat de renommage')
    for group in (graph.input,graph.output,graph.value_info,graph.initializer):names.update(v.name for v in group if v.name)
    for node in graph.node:names.update(n for n in (*node.input,*node.output) if n)
    mapping={name:f't{i:05d}' for i,name in enumerate(sorted(names))}
    def apply(m,table):
        g=m.graph
        for group in (g.input,g.output,g.value_info,g.initializer):
            for v in group:
                if v.name:v.name=table[v.name]
        for node in g.node:
            for group in (node.input,node.output):
                for i,name in enumerate(group):
                    if name:group[i]=table[name]
    derived=onnx.load_from_string(original);apply(derived,mapping)
    restored=onnx.load_from_string(derived.SerializeToString());apply(restored,{v:k for k,v in mapping.items()})
    check(restored.SerializeToString()==original,'renommage ONNX non réversible')
    return derived,mapping


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',choices=('import','cuda','vulkan'),default='import')
    retry=p.add_mutually_exclusive_group();retry.add_argument('--mechanical-v2',action='store_true');retry.add_argument('--mechanical-v3',action='store_true');args=p.parse_args()
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','build TVM doit masquer le GPU')
    check(digest(SOURCE)==SOURCE_SHA,'ONNX source différent')
    import onnx
    import tvm
    from tvm.relax.frontend.onnx import from_onnx
    check(tvm.__version__=='0.27.0.post1' and Path(tvm.__file__).resolve().is_relative_to(WORK/'site'),'TVM différent')
    if args.mechanical_v2:
        prior=json.loads((WORK/'build-cuda-v1/report.json').read_text())
        check(args.target=='cuda' and prior['status']=='refused' and 'No CUDA architecture was specified' in prior['reason'],
              'reprise uniquement de l’erreur architecture sans GPU')
    if args.mechanical_v3:
        prior=json.loads((WORK/'build-cuda-v2/report.json').read_text())
        check(args.target=='cuda' and prior['status']=='refused' and 'NVRTC compilation failed' in prior['reason'] and
              'input_/aligner/blocks_2/Concat_output_0_ptr' in prior['reason'],'reprise uniquement identifiant C invalide')
    version=3 if args.mechanical_v3 else 2 if args.mechanical_v2 else 1
    out=WORK/f'build-{args.target}-v{version}';out.mkdir()
    report={'scope':'CPU only, exact FP16 ONNX, default untuned pipeline','version':tvm.__version__,'target':args.target,
            'source_sha256':SOURCE_SHA,'runtime_enabled':{n:tvm.runtime.enabled(n) for n in ('llvm','vulkan','cuda','rocm','metal')},
            'codegen':{n:bool(tvm.get_global_func('target.build.'+n,allow_missing=True)) for n in ('llvm','vulkan','cuda','rocm','metal')}}
    start=time.monotonic()
    try:
        model=onnx.load(SOURCE)
        src=model.graph.input[0];check(src.name==INPUT and src.type.tensor_type.elem_type==onnx.TensorProto.FLOAT16 and
            [x.dim_value for x in src.type.tensor_type.shape.dim]==list(SHAPE),'contrat ONNX input')
        input_name=INPUT
        if args.mechanical_v3:
            model,mapping=rename_tensor_ids(model);input_name=mapping[INPUT]
            (out/'rename-map.json').write_text(json.dumps(mapping,indent=2)+'\n')
            onnx.save(model,out/'renamed.onnx')
            report.update(renamed_sha256=digest(out/'renamed.onnx'),rename_inverse_exact=True)
        mod=from_onnx(model,shape_dict={input_name:list(SHAPE)},dtype_dict={input_name:'float16'},keep_params_in_input=False)
        (out/'imported.relax.txt').write_text(mod.script())
        fn=mod['main'];check(len(fn.params)==1,'nombre input Relax différent')
        def tensor_type(t):return {'shape':[int(x) for x in t.shape],'dtype':str(t.dtype)}
        sig={'input':tensor_type(fn.params[0].ty),'output':tensor_type(fn.ret_ty)};report['signature']=sig
        check(sig=={'input':{'shape':list(SHAPE),'dtype':'float16'},
                    'output':{'shape':list(OUTPUT_SHAPE),'dtype':'float16'}},'contrat Relax différent')
        report['import_seconds']=time.monotonic()-start
        if args.target=='import':report['status']='imported';return 0
        if not report['codegen'][args.target]:report['status']='codegen-unavailable';return 3
        target=tvm.target.Target({'kind':'cuda','arch':'sm_89'} if args.target=='cuda' else {'kind':'vulkan'})
        start=time.monotonic()
        output=out/'module.so'
        # The wheel's NVCC helper consults Target.current() in addition to the build target.
        with target:
            executable=tvm.relax.build(mod,target=target)
            executable.export_library(str(output))
        report.update(status='compiled',build_seconds=time.monotonic()-start,artifact_sha256=digest(output),
                      artifact_bytes=output.stat().st_size,artifact=str(output))
        return 0
    except Exception as e:
        report.update(status='refused',reason=str(e));(out/'traceback.txt').write_text(traceback.format_exc());return 3
    finally:
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':raise SystemExit(main())
