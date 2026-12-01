#!/usr/bin/env python3
"""Isolated TensorRT-RTX portable CPU AOT screen of the exact stock GMFlow graph."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def validate_source(path, wanted):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=wanted:
        raise RuntimeError('SHA modèle différent')
    return data


def validate_contract(actual, expected):
    if actual!=expected:
        raise RuntimeError('contrat I/O différent')


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
WORK=ROOT/'build/chantier-nvidia/trt-rtx-1.7.1-probe'
SOURCE=Path('/dev/shm/kirari-gmflow-markdebug-v1/stock.onnx')
MODEL_SHA='d69a40b565a3bf7041523f045ddc6b53cac724228a68b51211b4a4e2104cef6a'
FULL_CONTROL=ROOT/'build/chantier-nvidia/lot3-gmflow-full-control-20261129/variant/model.onnx'
FULL_CONTROL_SHA='f7ee7aa3910a94f841935f73959f5c436bc70ad5ff3e778d2f04bf91981dbcf2'
MANIFEST=ROOT/'build/chantier-nvidia/lot3-gmflow-m3.AEiSBV/cpu/manifest.json'
MANIFEST_SHA='19fdc9fb95e4ad4717451e7919c8e2ceee94185f1c9521261be2aab3cc14d48a'
MAX_PLAN=256*1024**2


def contract(net):
    tensors=[net.get_input(i) for i in range(net.num_inputs)]+[net.get_output(i) for i in range(net.num_outputs)]
    return {t.name:{'shape':list(t.shape),'dtype':t.dtype.name} for t in tensors}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-aot',action='store_true',help='permit one default CPU AOT build after successful parse')
    parser.add_argument('--variant',choices=('stock','full-control'),default='stock')
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('ce banc CPU doit masquer tout GPU')
    import tensorrt_rtx_bindings as trt
    if trt.__version__!='1.7.1.116' or not Path(trt.__file__).resolve().is_relative_to(WORK/'site'):
        raise RuntimeError('mauvaise bibliothèque TensorRT-RTX')
    selected,selected_sha=(SOURCE,MODEL_SHA) if args.variant=='stock' else (FULL_CONTROL,FULL_CONTROL_SHA)
    source=validate_source(selected,selected_sha)
    manifest=json.loads(validate_source(MANIFEST,MANIFEST_SHA))
    expected={'frames':{'shape':[1,6,1152,1920],'dtype':'HALF'}}
    expected.update({name:{'shape':entry['shape'],'dtype':'HALF'} for name,entry in manifest['cases']['real-ab']['outputs'].items()})
    suffix='' if args.variant=='stock' else '-full-control'
    receipt=HERE/(('cpu-aot' if args.cpu_aot else 'parse')+suffix+'-v1.json')
    if receipt.exists():raise RuntimeError('reçu existant')
    report={'scope':'CPU only, exact GMFlow, no product change','runtime':trt.__version__,'module':trt.__file__,
            'model_sha256':selected_sha,'variant':args.variant,'status':'started','expected':expected}
    logger=trt.Logger(trt.Logger.WARNING)
    builder=trt.Builder(logger)
    network=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    onnx_parser=trt.OnnxParser(network,logger)
    start=time.monotonic()
    try:
        if not onnx_parser.parse(source):
            report.update(status='parse-refused',errors=[str(onnx_parser.get_error(i)) for i in range(onnx_parser.num_errors)])
            return 3
        report['bindings']=contract(network)
        validate_contract(report['bindings'],expected)
        report['layers']=network.num_layers
        report['status']='parsed'
        if not args.cpu_aot:return 0
        config=builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,1<<30)
        if args.variant=='full-control':
            config.clear_flag(trt.BuilderFlag.TF32)
            config.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
            if config.get_flag(trt.BuilderFlag.TF32):raise RuntimeError('TF32 encore actif')
            report['tf32']=False
        report['compute_capabilities']=config.num_compute_capabilities
        if config.num_compute_capabilities!=0:raise RuntimeError('AOT portable défaut non attesté')
        plan=builder.build_serialized_network(network,config)
        if plan is None:
            report['status']='aot-refused'
            return 3
        blob=bytes(plan)
        if not 0<len(blob)<=MAX_PLAN:raise RuntimeError(f'taille AOT hors budget {len(blob)}')
        output=WORK/f'gmflow-portable-aot{suffix}-v1.engine'
        with output.open('xb') as stream:stream.write(blob)
        report.update(status='aot-built',plan_bytes=len(blob),plan_sha256=hashlib.sha256(blob).hexdigest(),plan=str(output))
        return 0
    except Exception as exc:
        report.update(status='refused',reason=str(exc));return 3
    finally:
        report['cpu_seconds']=time.monotonic()-start
        with receipt.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')


if __name__=='__main__':raise SystemExit(main())
