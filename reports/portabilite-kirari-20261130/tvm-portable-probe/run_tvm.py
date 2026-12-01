#!/usr/bin/env python3
"""One resident TVM CUDA TFix B2 quality/time screen; not a Vulkan or reader result."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from build_tvm import WORK,ROOT,SHAPE,OUTPUT_SHAPE,SOURCE_SHA,digest,check

TRT=ROOT/'reports/portabilite-kirari-20261130/trt-witness/logs/kirari-portable-trt.Bhl6YL.temporalfix-b2.qualification.json'
INPUT=WORK/'fixture-tfix-v1/temporalfix-b2.input.f16';ORACLE=WORK/'fixture-tfix-v1/temporalfix-b2.output0.f32'
INPUT_SHA='ac829b1004be0863f92247356bdb2d9b253f253e2885fdfc33d97a1ce3e4ee94'
ORACLE_SHA='4feebf10304eb91e3fbdf2ea5638769571e6d7a2a4344e512bb05250e7a08fac'


def guard_metrics(got,base):
    # Prospective diagnostic, same block and TRT FP16 reference envelope (not product video guard).
    return bool(got['finite'] and all(got[k]<=1.1*base[k] for k in ('max_abs','rmse','p99_abs')))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--fp32-accum',action='store_true');args=p.parse_args()
    build_dir='build-cuda-fp32-accum-v2' if args.fp32_accum else 'build-cuda-v3'
    build=json.loads((WORK/build_dir/'report.json').read_text());baseline=json.loads(TRT.read_text())
    check(build['status']=='compiled' and build['rename_inverse_exact'] and build['source_sha256']==SOURCE_SHA and
          digest(Path(build['artifact']))==build['artifact_sha256'],'artifact TVM différent')
    check(digest(INPUT)==INPUT_SHA==baseline['input_sha256_raw_le'] and digest(ORACLE)==ORACLE_SHA==baseline['oracle_output_sha256_raw_le']
          and baseline['source_sha256']==SOURCE_SHA,'fixture/oracle différents')
    if not args.local_authorized:print('CPU preflight PASS');return 0
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='0','GPU 0 requis')
    import numpy as np
    import tvm
    check(tvm.__version__=='0.27.0.post1' and Path(tvm.__file__).resolve().is_relative_to(WORK/'site'),'TVM différent')
    out=WORK/('gpu-cuda-fp32-accum-v1' if args.fp32_accum else 'gpu-cuda-v1');out.mkdir()
    report={'scope':'TFix B2 exact FP16 source, CUDA only, resident service','recipe':'conv-fp32-accum' if args.fp32_accum else 'default','model_sha256':SOURCE_SHA,'artifact_sha256':build['artifact_sha256'],
            'compiler':build.get('compiler','nvrtc'),
            'comparison':'10% max/RMSE/p99 envelope versus archived TensorRT same block; not product quality','baseline':baseline['metrics']}
    try:
        dev=tvm.cuda(0);check(dev.exist and dev.compute_version=='8.9','appareil CUDA différent')
        report['device']=dev.device_name
        check('RTX 4070 Ti' in dev.device_name,'GPU attendu RTX 4070 Ti')
        mod=tvm.runtime.load_module(build['artifact']);vm=tvm.relax.VirtualMachine(mod,dev)
        x=np.fromfile(INPUT,dtype='<f2').reshape(SHAPE);ref=np.fromfile(ORACLE,dtype='<f4').reshape(OUTPUT_SHAPE)
        resident=tvm.runtime.tensor(x,device=dev);dev.sync()
        start=time.monotonic();raw=vm['main'](resident);dev.sync();report['first_service_ms']=(time.monotonic()-start)*1000
        host=raw.numpy();check(tuple(host.shape)==OUTPUT_SHAPE and host.dtype==np.float16,'contrat sortie GPU différent')
        diff=np.abs(host.astype(np.float64)-ref)
        finite=bool(np.isfinite(diff).all());report['metrics']={'finite':finite}
        if finite:
            idx=int(np.ceil(.99*diff.size))-1
            report['metrics'].update(max_abs=float(diff.max()),rmse=float(np.sqrt(np.mean(diff*diff))),
                                     p99_abs=float(np.partition(diff.ravel(),idx)[idx]))
        with (out/'output.f16').open('xb') as f:f.write(host.tobytes())
        if not guard_metrics(report['metrics'],baseline['metrics']):report['status']='quality-refused';return 3
        until=time.monotonic()+1.0
        while time.monotonic()<until:raw=vm['main'](resident);dev.sync()
        service=[]
        for _ in range(32):
            start=time.perf_counter_ns();raw=vm['main'](resident);dev.sync();service.append((time.perf_counter_ns()-start)/1000.)
        timing=vm.time_evaluator('main',dev,number=1,repeat=32,min_repeat_ms=0)(resident)
        costs=[float(v)*1e6 for v in timing.results]
        check(len(costs)==32 and all(np.isfinite(v) and v>0 for v in costs),'chrono TVM invalide')
        raw=vm['main'](resident);dev.sync();check(raw.numpy().tobytes()==host.tobytes(),'rejeu a changé sortie')
        report.update(status='quality-and-timing-passed',service_us=service,runtime_evaluator_us=costs,
                      output_sha256=digest(out/'output.f16'))
        return 0
    except Exception as exc:
        report.update(status='refused',reason=str(exc));return 3
    finally:
        (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':raise SystemExit(main())
