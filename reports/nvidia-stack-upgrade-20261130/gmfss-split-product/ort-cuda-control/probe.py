"""One exact GMFlow full-control ONNX, CUDA EP FP32/noTF32, no builder or fallback.

CPU-only preflight by default. GPU only after parent reservation, 4x9 historic M3 guard.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import onnx
import onnxruntime as ort

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3];BUILD=ROOT/'build/chantier-nvidia'
M3=BUILD/'lot3-gmflow-m3.AEiSBV';CPU=M3/'cpu';FULL=BUILD/'lot3-gmflow-full-control-20261129/variant/model.onnx'
SOURCE=Path('/tmp/kirari-gmfss-conv-cache-20261129/profil/.cache/kirari/modeles/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62-natif1-576x960-3a97c5c7739732c7-flow.onnx')
FULL_SHA='f7ee7aa3910a94f841935f73959f5c436bc70ad5ff3e778d2f04bf91981dbcf2';MANIFEST_SHA='19fdc9fb95e4ad4717451e7919c8e2ceee94185f1c9521261be2aab3cc14d48a'
sys.path.insert(0,str(ROOT/'tools/bench/span_native'))
import gmflow_m3 as m3
sys.path.insert(0,str(HERE.parent))
from audit_fullcold_gmflow import baseline,split
sys.path.insert(0,str(ROOT/'reports/portabilite-kirari-20261130/slang-cubecl/tfix-glue/backend-private-corrected-v1'))
from qualify_reader import graphics_preflight,snapshot

PROVIDER={'device_id':'0','use_tf32':'0','arena_extend_strategy':'kSameAsRequested','gpu_mem_limit':str(5*1024**3),
          'cudnn_conv_algo_search':'DEFAULT','cudnn_conv_use_max_workspace':'0','do_copy_in_default_stream':'1'}
SCOPE='diagnostic CUDA EP only, exact full-control FP32 arithmetic and FP16 IO, no TensorRT EP or fallback; no product'


def sha(path):return m3.digest(Path(path))
def check(ok,why):m3.require(ok,why)
def dump(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')


def preflight(private_cudnn=False):
    check(ort.__version__=='1.31.0' and 'CUDAExecutionProvider' in ort.get_available_providers(),'ORT CUDA EP absent/version')
    check(sha(SOURCE)==m3.MODEL_SHA256 and sha(FULL)==FULL_SHA and sha(CPU/'manifest.json')==MANIFEST_SHA,'source, full et oracle')
    manifest=m3.verify_prepare(type('Args',(),{'prepared':CPU,'model':SOURCE})())
    ident=json.loads((FULL.parent/'manifest.json').read_text());check(ident['original_sha256']==m3.MODEL_SHA256 and ident['model_sha256']==FULL_SHA and ident['variant']=='full-control','dérivation')
    historical=json.loads((FULL.parents[1]/'qualified/identity.json').read_text())
    check(historical['oracle_manifest_sha256']==MANIFEST_SHA and historical['precision_flags']==['--noTF32'] and historical['model_sha256']==FULL_SHA,'identité témoin TRT')
    graph=onnx.load(FULL,load_external_data=False);onnx.checker.check_model(graph)
    def port(v):return (v.type.tensor_type.elem_type,tuple(d.dim_value for d in v.type.tensor_type.shape.dim))
    check({v.name:port(v) for v in graph.graph.input}=={'frames':(onnx.TensorProto.FLOAT16,m3.SHAPE)},'entrée stock différente')
    check({v.name:port(v) for v in graph.graph.output}=={n:(onnx.TensorProto.FLOAT16,s) for n,s in m3.OUTPUTS.items()},'sorties stock différentes')
    check(all(t.data_location!=onnx.TensorProto.EXTERNAL for t in graph.graph.initializer),'poids externes inattendus')
    cases={}
    for name in m3.CASE_NAMES:
        rows={}
        for label,folder in (('trt113',M3/'production-113'),('trt115',M3/'fast/baseline')):
            old=baseline(folder,name);rows[label]={'metrics_sha256':sha(folder/name/'metrics.json'),'raw_sha256':{k:v['sha256_raw'] for k,v in old.items()}}
        cases[name]={'oracle':manifest['cases'][name],'historical':rows}
    provider=Path(ort.__file__).parent/'capi/libonnxruntime_providers_cuda.so'
    linked=subprocess.check_output(['ldd',str(provider)],text=True,timeout=10)
    check('not found' not in linked and 'libcublas.so.13' in linked and 'libcudart.so.13' in linked,'runtime CUDA13 non résolu')
    receipt=None
    if private_cudnn:
        path=HERE/'cudnn-preflight.json';r=json.loads(path.read_text());alias=Path(r['alias'])
        check(not r['gpu'] and r['package']=='nvidia-cudnn-cu13==9.24.0.43' and os.environ.get('LD_LIBRARY_PATH')==r['ld_library_path'] and
              alias.is_symlink() and alias.resolve()==Path(r['files']['libcudnn.so.9']['path']),'cuDNN loader privé différent')
        check(all(Path(v['path']).stat().st_size==v['bytes'] and sha(v['path'])==v['sha256'] for v in r['files'].values()),'cuDNN wheel modifié')
        receipt={'sha256':sha(path),'package':r['package'],'files':r['files'],'ld_library_path':r['ld_library_path']}
    return {'gpu':False,'scope':SCOPE,'source_sha256':m3.MODEL_SHA256,'model':str(FULL),'model_sha256':FULL_SHA,
            'manifest_sha256':MANIFEST_SHA,'ort':ort.__version__,'provider_library':{'path':str(provider),'sha256':sha(provider),'ldd':linked},
            'provider_options':PROVIDER,'session_disable_cpu_ep_fallback':'1','python_enable_fallback':0,'graph_nodes':len(graph.graph.node),
            'cases':cases,'guard':'m3.eligible both 11.3 and 11.5; floor45 flow/metric,55 RGB; mask12/13 flips unchanged',
            'scratch_budget_bytes':512*1024**2,'service_if_green':{'warm':4,'iterations':16,'device_io':True,'profiling':False},'private_cudnn':receipt}


def profile_contract(path):
    rows=json.loads(Path(path).read_text());nodes=[r for r in rows if r.get('cat')=='Node' and r.get('name','').endswith('_kernel_time')]
    providers=Counter(r.get('args',{}).get('provider','MISSING') for r in nodes)
    result={'path':str(path),'sha256':sha(path),'nodes':len(nodes),'providers':dict(providers),
            'ops_by_provider':{p:dict(Counter(r.get('args',{}).get('op_name','?') for r in nodes if r.get('args',{}).get('provider','MISSING')==p)) for p in providers}}
    result['pass']=bool(nodes) and set(providers)=={'CUDAExecutionProvider'}
    return result


def loaded_cudnn(c):
    paths=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '/libcudnn' in line and '.so' in line})
    if not c['private_cudnn']:return {'paths':paths,'attested':False}
    files=c['private_cudnn']['files'];used={}
    for path in paths:
        p=Path(path);check(p.name in files and p.resolve()==Path(files[p.name]['path']),'cuDNN chargé hors wheel')
        used[p.name]={'path':str(p),'sha256':sha(p)};check(used[p.name]['sha256']==files[p.name]['sha256'],'cuDNN chargé différent')
    return {'paths':paths,'files':used,'attested':bool(used) and 'libcudnn.so.9' in used}


def run(out,c):
    check(out.parent==HERE and not out.exists() and shutil.disk_usage(BUILD).free>1024**3,'sortie/espace privé')
    with split.gpu_lock(quiet=False):
        out.mkdir();dump(out/'contract.json',c);graphics_preflight(out);snapshot(out/'gpu-before.csv')
        scratch=Path(tempfile.mkdtemp(dir=BUILD,prefix='kirari-gmflow-ort-cuda.'));dump(out/'scratch.json',{'path':str(scratch)})
        os.environ['CUDA_CACHE_DISABLE']='1';os.environ['XDG_CACHE_HOME']=str(scratch/'cache')
        opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
        opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False;opts.enable_profiling=True;opts.profile_file_prefix=str(scratch/'ort-cuda-placement')
        opts.add_session_config_entry('session.disable_cpu_ep_fallback','1')
        session=None;results={};profile=None
        try:
            # Constructor may refuse a graph with one CPU-only node. No Python retry.
            start=time.monotonic()
            session=ort.InferenceSession(str(FULL),sess_options=opts,providers=[('CUDAExecutionProvider',PROVIDER)],enable_fallback=0)
            session.disable_fallback();opts_actual=session.get_provider_options()
            dump(out/'session.json',{'creation_seconds':time.monotonic()-start,'providers':session.get_providers(),'provider_options':opts_actual})
            check('CUDAExecutionProvider' in session.get_providers() and 'TensorrtExecutionProvider' not in session.get_providers() and
                  opts_actual['CUDAExecutionProvider'].get('use_tf32')=='0','CUDA EP/noTF32 effectif absent')
            check([(x.name,x.type,tuple(x.shape)) for x in session.get_inputs()]==[('frames','tensor(float16)',m3.SHAPE)] and
                  {x.name:(x.type,tuple(x.shape)) for x in session.get_outputs()}=={k:('tensor(float16)',v) for k,v in m3.OUTPUTS.items()},'contrat ORT différent')
            for name in m3.CASE_NAMES:
                case=CPU/name;proof=c['cases'][name]['oracle'];x=np.fromfile(case/'input.f16','<f2').reshape(m3.SHAPE)
                actual=session.run(list(m3.OUTPUTS),{'frames':x});d=scratch/name;d.mkdir();rows={}
                if not results:
                    loaded=loaded_cudnn(c);dump(out/'runtime-loaded.json',loaded)
                    if c['private_cudnn']:check(loaded['attested'],'cuDNN dynamique non attesté')
                base={label:baseline(folder,name) for label,folder in (('trt113',M3/'production-113'),('trt115',M3/'fast/baseline'))}
                for (role,shape),value in zip(m3.OUTPUTS.items(),actual,strict=True):
                    check(value.shape==shape and value.dtype==np.float16,'dtype/shape output')
                    ref=np.fromfile(case/proof['outputs'][role]['file'],'<f4').reshape(shape)
                    path=d/m3.raw_filename(role,'output',shape);value.tofile(path);got=m3.metrics(value,ref,role)
                    eligibility={k:m3.eligible(got,b[role],role) for k,b in base.items()}
                    row={'metrics':got,'eligible_against':eligibility,'eligible':all(eligibility.values()),'output_sha256':sha(path),'bytes':path.stat().st_size}
                    if role.startswith('/metricnet/'):
                        check(np.all(np.isin(value[:,12:14],(0,1))) and np.all(np.isin(ref[:,12:14],(0,1))),'mask non binaire')
                        row['mask_flips']=[int(np.count_nonzero(value[:,ch]!=ref[:,ch])) for ch in (12,13)]
                    rows[role]=row
                dump(out/(name+'.metrics.json'),rows);results[name]=rows
                check(sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file())<=c['scratch_budget_bytes'],'scratch >512MiB')
                print(name,sum(r['eligible'] for r in rows.values()),'/9',flush=True)
                if not all(r['eligible'] for r in rows.values()):break
            profile=profile_contract(session.end_profiling());dump(out/'placement.json',profile)
            check(profile['pass'],'CPU fallback / placement non attesté')
            all_green=len(results)==4 and all(row['eligible'] for rows in results.values() for row in rows.values())
            timing=None
            if all_green:
                # Same session, profiling ended; pure resident service latency (not GPU kernel-only time).
                case=CPU/'real-ab';x=np.fromfile(case/'input.f16','<f2').reshape(m3.SHAPE)
                xgpu=ort.OrtValue.ortvalue_from_numpy(x,'cuda',0);io=session.io_binding();io.bind_ortvalue_input('frames',xgpu)
                outputs={role:ort.OrtValue.ortvalue_from_shape_and_type(shape,np.float16,'cuda',0) for role,shape in m3.OUTPUTS.items()}
                for name,v in outputs.items():io.bind_ortvalue_output(name,v)
                io.synchronize_inputs();samples=[]
                for i in range(20):
                    t=time.perf_counter();session.run_with_iobinding(io);io.synchronize_outputs();elapsed=(time.perf_counter()-t)*1000
                    if i>=4:samples.append(elapsed)
                for role,v in outputs.items():
                    check(hashlib.sha256(v.numpy().tobytes()).hexdigest()==results['real-ab'][role]['output_sha256'],'resident sortie différente')
                timing={'resident_service_ms':samples,'p50_ms':float(np.median(samples)),'p95_ms':float(np.percentile(samples,95)),
                        'scope':'same session, bound device IO, no output upload/download during interval, synced service (not GPU-only)'}
            dump(out/'decision.json',{'complete':len(results)==4,'eligible':all_green,'pass_count':sum(row['eligible'] for rows in results.values() for row in rows.values()),
                                      'tested':len(results)*9,'total':36,'stop_first_red':True,'placement_pass':profile['pass'],'timing':timing,'results':results,'scratch':str(scratch)})
            print('36/36' if all_green else 'guard red',flush=True)
            if not all_green:return 3
        except Exception as e:
            dump(out/'terminal-error.json',{'type':type(e).__name__,'error':str(e),'completed_cases':list(results),'placement':profile})
            if not (out/'runtime-loaded.json').exists():
                try:dump(out/'runtime-loaded.json',loaded_cudnn(c))
                except Exception:pass
            raise
        finally:
            if session is not None and profile is None:
                try:profile_path=session.end_profiling();print('profile',profile_path,flush=True)
                except Exception:pass
            snapshot(out/'gpu-after.csv')
    return 0


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,required=True);a.add_argument('--local-authorized',action='store_true');a.add_argument('--private-cudnn',action='store_true');v=a.parse_args();c=preflight(v.private_cudnn)
    if v.local_authorized:raise SystemExit(run(v.out.resolve(),c))
    dump(v.out.resolve(),c);print('CPU PASS exact 4x9 oracle/2 baselines/FP32 full-control/provider runtime, no GPU')
