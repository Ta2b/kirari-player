#!/usr/bin/env python3
"""One exact quality screen, TensorRT-RTX AOT → JIT/runtime, same archived GMFlow M3 oracles."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from probe import HERE, ROOT, WORK, MANIFEST, MANIFEST_SHA, validate_source


def validate_engine_contract(actual,expected):
    want={n:{**spec,'format':'LINEAR','location':'DEVICE','mode':'INPUT' if n=='frames' else 'OUTPUT'}
          for n,spec in expected.items()}
    if actual!=want:raise RuntimeError('contrat I/O engine différent')


def check(condition,reason):
    if not condition:raise RuntimeError(reason)


def dump(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def graphics_preflight(out):
    pmon=subprocess.check_output(['nvidia-smi','pmon','-s','u','-d','1','-c','3'],text=True,timeout=8)
    (out/'pmon-before.txt').write_text(pmon)
    known={'kwin_wayland','plasmashell','polkit-kde-auth','Xwayland','Codex','Code'}
    exceptions={'/opt/brave-bin/brave','/usr/lib/electron42/electron'}
    for line in pmon.splitlines():
        f=line.split()
        if not f or f[0].startswith('#'):continue
        check(len(f)>=10 and f[1].isdecimal() and f[2] in ('G','C+G') and f[5] in ('0','-') and f[6] in ('0','-'),
              'processus calcul/vidéo concurrent')
        if f[9] not in known:
            proc=Path('/proc')/f[1];exe=os.readlink(proc/'exe')
            args=[x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
            if len(args)==1:args=shlex.split(args[0])
            check(exe in exceptions and '--type=gpu-process' in args,'processus graphique non identifié')


def run_gpu(out,report,plan,expected,manifest,variant):
    import numpy as np
    import tensorrt_rtx_bindings as trt
    from cuda.bindings import runtime as cuda
    sys.path.insert(0,str(ROOT/'tools/bench/span_native'))
    from gmflow_m3 import metrics,eligible,raw_filename,CASE_NAMES
    check(trt.__version__=='1.7.1.116' and Path(trt.__file__).resolve().is_relative_to(WORK/'site'),'runtime RTX différent')
    def call(result):
        check(result[0]==cuda.cudaError_t.cudaSuccess,f'CUDA {result[0]}')
        return result[1] if len(result)==2 else result[1:]
    call(cuda.cudaSetDevice(0))
    logger=trt.Logger(trt.Logger.WARNING);runtime=trt.Runtime(logger)
    start=time.monotonic();engine=runtime.deserialize_cuda_engine(plan)
    check(engine is not None,'désérialisation refusée')
    report['deserialize_seconds']=time.monotonic()-start
    actual={}
    for i in range(engine.num_io_tensors):
        n=engine.get_tensor_name(i)
        actual[n]={'shape':list(engine.get_tensor_shape(n)),'dtype':engine.get_tensor_dtype(n).name,
                   'format':engine.get_tensor_format(n).name,'location':engine.get_tensor_location(n).name,
                   'mode':engine.get_tensor_mode(n).name}
    report['bindings']=actual;validate_engine_contract(actual,expected)
    inspector=engine.create_engine_inspector()
    info=inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    check(bool(info),'Engine Inspector vide');(out/'inspector.json').write_text(info+'\n')
    start=time.monotonic();context=engine.create_execution_context()
    check(context is not None,'création/JIT contexte refusé')
    report['context_seconds']=time.monotonic()-start
    ptrs={};stream=None
    try:
        stream=call(cuda.cudaStreamCreate())
        host={n:np.empty(spec['shape'],dtype='<f2') for n,spec in expected.items()}
        for n,array in host.items():
            ptrs[n]=call(cuda.cudaMalloc(array.nbytes))
            check(context.set_tensor_address(n,ptrs[n]),f'adresse binding refusée {n}')
        baseline_dir=(HERE.parent/'gmfss-split-product/gmflow-fullcold-audit-v2' if variant=='stock' else
                      ROOT/'build/chantier-nvidia/lot3-gmflow-full-control-20261129/qualified')
        for case in CASE_NAMES:
            rec=manifest['cases'][case];folder=MANIFEST.parent/case
            data=validate_source(folder/'input.f16',rec['input_sha256'])
            host['frames'][...]=np.frombuffer(data,dtype='<f2').reshape(expected['frames']['shape'])
            call(cuda.cudaMemcpy(ptrs['frames'],host['frames'].ctypes.data,host['frames'].nbytes,cuda.cudaMemcpyKind.cudaMemcpyHostToDevice))
            start=time.monotonic()
            check(context.execute_async_v3(stream),'enqueue refusé')
            call(cuda.cudaStreamSynchronize(stream))
            enqueue_seconds=time.monotonic()-start
            scores={};d=out/case;d.mkdir()
            base=json.loads((baseline_dir/case/'metrics.json').read_text())
            for n,entry in rec['outputs'].items():
                array=host[n]
                call(cuda.cudaMemcpy(array.ctypes.data,ptrs[n],array.nbytes,cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost))
                ref=np.frombuffer(validate_source(folder/entry['file'],entry['sha256']),dtype='<f4').reshape(entry['shape'])
                score=metrics(array,ref,n);score['eligible']=eligible(score,base[n],n)
                raw=d/raw_filename(n,'output',tuple(array.shape))
                with raw.open('xb') as fp:fp.write(array.tobytes())
                score['sha256_raw']=hashlib.sha256(array.tobytes()).hexdigest();scores[n]=score
            dump(d/'metrics.json',scores)
            report['cases'][case]={'eligible_roles':sum(x['eligible'] for x in scores.values()),'roles':len(scores),
                                  'enqueue_wall_seconds_diagnostic':enqueue_seconds}
            if not all(x['eligible'] for x in scores.values()):
                report['status']='quality-refused';return 3
        report['status']='quality-screen-passed';return 0
    finally:
        if stream is not None:call(cuda.cudaStreamSynchronize(stream))
        for ptr in ptrs.values():call(cuda.cudaFree(ptr))
        if stream is not None:call(cuda.cudaStreamDestroy(stream))
        loaded=sorted({line.rsplit(None,1)[-1].strip() for line in Path('/proc/self/maps').read_text().splitlines()
                       if any(s in line for s in ('libtensorrt_rtx','libtensorrt_onnxparser_rtx','libcuda.so','libcudart.so','libnvrtc.so'))})
        report['loaded_libraries']=loaded
        check(any(str(WORK/'site/tensorrt_rtx_libs/libtensorrt_rtx.so.1')==p for p in loaded),'bibliothèque RTX réelle non attestée')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true')
    p.add_argument('--variant',choices=('stock','full-control'),default='stock');args=p.parse_args()
    suffix='' if args.variant=='stock' else '-full-control'
    aot=json.loads((HERE/f'cpu-aot{suffix}-v1.json').read_text());check(aot['status']=='aot-built','AOT non qualifié CPU')
    check(aot.get('variant','stock')==args.variant,'variante AOT inattendue')
    if args.variant=='full-control':check(aot.get('tf32') is False,'TF32 non attesté')
    plan=validate_source(Path(aot['plan']),aot['plan_sha256']);manifest=json.loads(validate_source(MANIFEST,MANIFEST_SHA))
    check(len(plan)==aot['plan_bytes'],'taille plan différente')
    if not args.local_authorized:print('CPU preflight PASS');return 0
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='0','GPU attendu explicitement 0')
    out=WORK/f'gpu-quality{suffix}-v1';report={'scope':'same exact AOT, no builder, diagnostic quality','variant':args.variant,
                                               'plan_sha256':aot['plan_sha256'],'cases':{}}
    with open('/run/user/1000/kirari-banc-zml-1000.lock','rb') as first,(ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as second:
        for lock in (first,second):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();graphics_preflight(out)
        smi=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,driver_version','--format=csv,noheader'],text=True,timeout=10).strip()
        check([v.strip() for v in smi.split(',')]==['GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31','620.70.06'],'GPU/pilote différent')
        try:return run_gpu(out,report,plan,aot['expected'],manifest,args.variant)
        except Exception as exc:report.update(status='runtime-refused',reason=str(exc));return 3
        finally:dump(out/'report.json',report)


if __name__=='__main__':raise SystemExit(main())
