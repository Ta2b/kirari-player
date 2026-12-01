"""TemporalFix S1 HWC8 GPT, six routes bornées, oracle indépendant avant ABBA."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT=Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
for path in ('tools/bench/span_native','tools/bench/kernel_portable/triton_tfix','tools/bench/zml'):
    sys.path.insert(0,str(ROOT/path))
from tfix_conf_layout import (INPUT,OUTPUT,NAMES,case_data,check_bindings,eligible,logical_hash,
                              logical_output,oracle_session,quality,runtime_environment)
from qualify_trt_linear import pack,saved_routes
from serie import essai_exclusif

HOME=Path(__file__).parent
KIT=ROOT/'build/chantier-nvidia/trt-11.5-candidat'
TRT=KIT/'oss-build/trtexec'
LIB=KIT/'TensorRT-11.5.0.63/lib'
OLD=ROOT/'build/chantier-nvidia/tfix-conf-layout-20261129'
BASE=OLD/'hwc8-115/model.plan'
BASE_INSPECTOR=OLD/'hwc8-115/build.layers.json'
PROFILE=ROOT/'build/chantier-nvidia/lot2-drba-reprise-20261128/profil/.cache/kirari'
MODEL=PROFILE/'modeles/temporalfix_s1_v1.1_op18_fp16-fusion1-window-half-540x960-90deed0d4b672c91-conf.onnx'
FIRST002=Path('/tmp/kirari-tfix-s1-b2-conf-first2-20261129/conf-first002.input.f16')
FIRST013=Path('/tmp/kirari-tfix-s1-conf-first13-20261129/conf-first013.input.f16')
ADAPTER=Path('/tmp/kirari-tfix-head-preflight.VCG3b3/trt115.so')
VERSION=110500
CAMPAIGNS=(('fast5','-tactic:global_tactics=[on|off] -cask:allow_tactic_updates=[off|on] '
                    '-tactic:tiled_layout=[on|off] -cask_fusion:cost=[on|off]',5,300),
           ('tactics40','-cask_fusion:num_tactics=40',1,90))
LIMIT=100*1024**2
RTX_LOCK=ROOT/'build/chantier-nvidia/rtx.lock'
EXPECTED_CASES=('mire-uniforme-20261128',str(FIRST002),str(FIRST013))


def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def array_digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def require(yes,reason):
    if not yes: raise RuntimeError(reason)


class ArtifactBudgetExceeded(Exception):
    pass  # Fatal: do not catch as a recoverable candidate error.


class ProcessGroupCleanupError(Exception):
    pass  # Fatal: no further GPU work may be started in this run.


def budget(out):
    total=0
    for p in out.rglob('*'):
        # Le tuner peut remplacer/supprimer un fichier d'itération au même instant.
        try:
            if p.is_file(): total+=p.stat().st_size
        except FileNotFoundError:
            continue
    if total>LIMIT:
        raise ArtifactBudgetExceeded(f'budget artefacts 100 MiB dépassé ({total} octets) ; arrêt')
    return total


def group_exists(pgid):
    try: os.killpg(pgid,0)
    except ProcessLookupError: return False
    return True


def wait_group_gone(child,seconds):
    deadline=time.monotonic()+seconds
    while True:
        child.poll()  # Récolter le leader sans confondre sa fin avec celle du groupe.
        if not group_exists(child.pid): return True
        if time.monotonic()>=deadline: return False
        time.sleep(.05)


def terminate_group(child):
    # start_new_session=True garantit PGID=PID de ce lancement précis.
    # Le trtexec tuné fait fork/exec sans changer de groupe. Ne jamais signaler
    # un PID ou nom de processus extérieur au groupe ainsi créé.
    if wait_group_gone(child,0): return
    for sig,seconds in ((signal.SIGTERM,3),(signal.SIGKILL,10)):
        try: os.killpg(child.pid,sig)
        except ProcessLookupError:
            child.poll()
            return
        # Même si le leader est déjà sorti, un enfant de route peut survivre.
        if wait_group_gone(child,seconds): return
    raise ProcessGroupCleanupError(f'PGID {child.pid} toujours présent après SIGKILL ; arrêt total, vérifier le GPU')


def run_group(cmd,folder,env,log,timeout,root):
    budget(root)
    child=subprocess.Popen(cmd,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        deadline=time.monotonic()+timeout
        while True:
            left=deadline-time.monotonic()
            if left<=0: raise subprocess.TimeoutExpired(cmd,timeout)
            try: rc=child.wait(timeout=min(.5,left))
            except subprocess.TimeoutExpired:
                budget(root)  # Inclut le packed temporaire et les campagnes déjà conservées.
                continue
            if group_exists(child.pid):
                raise ProcessGroupCleanupError(f'leader PGID {child.pid} sorti mais groupe encore présent')
            budget(root)
            return rc
    except BaseException:
        try: terminate_group(child)
        except BaseException as cleanup:
            raise ProcessGroupCleanupError(f'nettoyage du PGID {child.pid} non prouvé ; arrêt total, vérifier le GPU') from cleanup
        raise


def runtime_group_command(cmd,folder,name,root,timeout):
    cmd=list(map(str,cmd)); env=runtime_environment(LIB)
    write(folder/f'{name}.command.json',cmd)
    write(folder/f'{name}.runtime.json',{'LD_LIBRARY_PATH':env['LD_LIBRARY_PATH'],'version':VERSION})
    with (folder/f'{name}.log').open('w') as log:
        rc=run_group(cmd,folder,env,log,timeout,root)
    if rc: raise subprocess.CalledProcessError(rc,cmd)
    with (folder/f'{name}.log').open() as log:
        banner=''.join(log.readline() for _ in range(5))
    require(f'[TensorRT v{VERSION}]' in banner,'runtime inattendu')


@contextmanager
def project_gpu_lock():
    # Toujours après essai_exclusif() ; même ordre que les bancs du pilote.
    with RTX_LOCK.open('rb') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        yield


def require_not_playing():
    proc=subprocess.run(['pgrep','-x','kirari'],capture_output=True,text=True,timeout=10)
    require(proc.returncode==1,'Kirari actif (ou pgrep indisponible) ; aucune opération GPU autorisée')


def prior():
    value=json.loads((OLD/'qualification.json').read_text())
    require(value['eligible'] and tuple(x['label'] for x in value['cases'])==EXPECTED_CASES,'ancien contrôle non attesté')
    require(value['ort_providers']==['CPUExecutionProvider'],'ancien oracle non CPU')
    return value


def inputs():
    archive=prior()
    for p,row in zip((None,FIRST002,FIRST013),archive['cases'],strict=True):
        logical=case_data(p)
        require(tuple(logical.shape)==INPUT and logical.dtype==np.float16 and logical_hash(logical)==row['input_logical_sha256'],'entrée logique modifiée')
        physical=pack(logical,'hwc8')
        expected=row['plans']['hwc8-115']['input']
        require(physical.shape==(6,270,480,32) and physical.nbytes==expected['bytes'] and
                array_digest(physical)==expected['sha256'] and not np.any(physical[...,25:].view(np.uint16)),
                'entrée HWC8 physique (padding/hash) différente')
        yield row,logical,physical


def build_flags():
    # Le graphe et les tactiques du contrôle sont FP16. Bloquer TF32 si une route introduit FP32.
    return [f'--onnx={MODEL}','--device=0','--builderOptimizationLevel=5','--tilingOptimizationLevel=3',
            '--inputIOFormats=hwc8','--outputIOFormats=hwc8','--noTF32','--profilingVerbosity=detailed']


def preflight(out):
    hashes=json.loads((OLD/'sha256.json').read_text()); plans=json.loads((OLD/'plans.sha256.json').read_text())
    for p in (TRT,MODEL,FIRST002,FIRST013): require(digest(p)==hashes[str(p)],f'SHA historique modifié : {p}')
    require(digest(BASE)==plans['hwc8-115'],'plan HWC8 changé')
    require(ADAPTER.is_file() and all((LIB/f).is_file() for f in ('libnvinfer.so.11','libnvonnxparser.so.11')),'runtime/adapter absent')
    links=subprocess.run(['ldd',str(ADAPTER)],env=runtime_environment(LIB),capture_output=True,text=True,check=True,timeout=15).stdout
    (out/'adapter.libs.log').write_text(links)
    require(str(LIB/'libnvinfer.so.11') in links and 'not found' not in links,'adapter lié à un runtime inattendu')
    check_bindings(BASE_INSPECTOR,'hwc8')
    layers=json.loads(BASE_INSPECTOR.read_text())['Layers']
    require(len(layers)==3 and all(x['LayerType']=='CaskConvolution' for x in layers),'témoin head inattendu')
    archive=prior()
    data={row['label']:{'logical_sha':row['input_logical_sha256'],'physical_sha':array_digest(physical),
                        'oracle_sha':row['oracle_sha256'],'old_logical_result_sha':row['plans']['hwc8-115']['output_logical_sha256']}
          for row,_,physical in inputs()}
    report={'identity':{str(p):digest(p) for p in (TRT,MODEL,BASE,BASE_INSPECTOR,FIRST002,FIRST013,ADAPTER,OLD/'qualification.json')},
            'ort_previous':archive['ort_version'],'cases':data,'layers':[(x['Name'],x['TacticName']) for x in layers],
            'campaigns':[{ 'label':label,'route':r,'expected_count':n,'tuning_timeout_s':t} for label,r,n,t in CAMPAIGNS],
            'build_flags':build_flags(),'physical_input_bytes':49766400,'physical_output_bytes':12441600,
            'retained_limit_bytes':LIMIT,'selection':'p50 et p95 ≥5% dans deux ABBA ; p99 non dégradé',
            'gpu_lock_order':['essai_exclusif',str(RTX_LOCK)],'playing_guard':'pgrep -x kirari doit retourner 1'}
    # La syntaxe et le nombre de routes sont testés hors GPU, pas supposés.
    env=runtime_environment(LIB); env['CUDA_VISIBLE_DEVICES']=''
    for label,route,count,_ in CAMPAIGNS:
        cmd=[str(TRT),*build_flags(),f'--tuneBuildRoutes={route}','--tuningSearch=fast','--dryRun']
        run=subprocess.run(cmd,env=env,cwd=out,capture_output=True,text=True,timeout=30)
        (out/f'{label}.dry-run.log').write_text(run.stdout+run.stderr)
        require(run.returncode==0 and f'--dryRun: {count} build routes would be tried:' in run.stdout and
                'TensorRT v110500' in run.stdout,'route dry-run invalide')
    write(out/'preflight.json',report)
    return report


def inspect(plan,folder,root):
    require_not_playing()
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/'engine.layers.json'
    runtime_group_command([TRT,f'--loadEngine={plan}','--device=0','--skipInference',f'--exportLayerInfo={dest}'],
                    folder,'inspect',root,timeout=90)
    check_bindings(dest,'hwc8')
    return {'file':str(dest),'sha256':digest(dest),'layers':[(x['Name'],x['LayerType'],x.get('TacticName'))
                                                           for x in json.loads(dest.read_text())['Layers']]}


def gpu_worker(out,request):
    # Processus distinct pour libérer le contexte PyTorch avant trtexec/timings.
    require(os.environ.get('KIRARI_TFIX_HEAD_LOCK_HELD')=='1','worker hors orchestration GPU')
    require_not_playing()
    import torch
    from bench_head import Trt
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    require(torch.cuda.get_device_capability()==(8,9) and '4070 Ti' in torch.cuda.get_device_name(),'GPU différent du témoin Ada')
    items=json.loads(request.read_text())
    sess,ort_ver=oracle_session(MODEL,2)
    archive=prior(); require(ort_ver==archive['ort_version'],'version ORT différente de l’oracle attesté')
    cases=[]
    for row,logical,physical in inputs():
        (ref,)=sess.run([NAMES[1]],{NAMES[0]:logical.astype(np.float32)})
        require(ref.dtype==np.float32 and ref.shape==OUTPUT and np.isfinite(ref).all() and
                array_digest(ref.astype('<f4',copy=False))==row['oracle_sha256'],'oracle CPU ne reproduit pas le SHA historique')
        cases.append((row,physical,ref))
    summary={'cuda_device':torch.cuda.get_device_name(),'ort':ort_ver,'providers':sess.get_providers(),'plans':{}}
    for label,plan_path in items.items():
        require_not_playing()
        folder=out/label; folder.mkdir(exist_ok=True,parents=True)
        results={'eligible':False,'cases':[],'plan_sha':digest(Path(plan_path))}
        dut=None
        try:
            dut=Trt(ADAPTER,Path(plan_path),folder/'runtime-context-inspector.json')
            require((dut.ip,dut.op)==(32,8),'strides de contexte non HWC8')
            stream=torch.cuda.Stream()
            for row,physical,oracle in cases:
                require_not_playing()
                previous=row['plans']['hwc8-115']
                source=torch.from_numpy(physical).to('cuda')
                dest=torch.empty((6,270,480,8),dtype=torch.float16,device='cuda')
                with torch.cuda.stream(stream):
                    stream.wait_stream(torch.cuda.default_stream()); dest.fill_(float('nan'))
                    dut.bind(source,dest); dut.launch(stream); stream.synchronize()
                    raw=dest.cpu().numpy()
                logical,padding=logical_output(raw.reshape(-1),OUTPUT,'hwc8')
                got=quality(logical,oracle); logical_sha=logical_hash(logical)
                gate=eligible(got,previous['quality'])
                # Rejouer exactement le plan archivé avant d'admettre un candidat.
                if label=='baseline': gate=gate and logical_sha==previous['output_logical_sha256']
                results['cases'].append({'label':row['label'],'quality':got,'eligible':bool(gate),
                                         'bits_identical_to_saved':logical_sha==previous['output_logical_sha256'],
                                         'output_logical_sha':logical_sha,'padding':padding,
                                         'input_physical_sha':array_digest(physical),'oracle_sha':row['oracle_sha256']})
                del source,dest,raw,logical
            results['eligible']=len(results['cases'])==3 and all(r['eligible'] for r in results['cases'])
        except (RuntimeError,ValueError,OSError) as e:
            results['error']=str(e)
        finally:
            torch.cuda.synchronize()
            if dut is not None: dut.close()
            torch.cuda.empty_cache()
        summary['plans'][label]=results
        print('qualification',label,results['eligible'],flush=True)
        write(out/'worker-results.json',summary)


def validate(out,plans,root):
    require_not_playing()
    out.mkdir(exist_ok=True,parents=True)
    request=out/'worker-request.json'; write(request,{label:str(p) for label,p in plans.items()})
    env=runtime_environment(LIB); env['KIRARI_TFIX_HEAD_LOCK_HELD']='1'
    env.update({'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'})
    with (out/'worker.log').open('w') as log:
        cmd=[sys.executable,str(Path(__file__).resolve()),'worker','--out',str(out),'--request',str(request)]
        rc=run_group(cmd,out,env,log,240,root)
        if rc: raise subprocess.CalledProcessError(rc,cmd)
    return json.loads((out/'worker-results.json').read_text())['plans']


def tune(out,physical,root):
    out.mkdir()
    candidates={}; routes=[]
    for label,route,count,timeout in CAMPAIGNS:
        require_not_playing()
        d=out/label; d.mkdir()
        cmd=[TRT,*build_flags(),f'--tuneBuildRoutes={route}','--tuningSearch=fast',f'--tuningTimeOut={timeout}',
             '--saveAllEngines',f'--saveEngine={d/"tuned.plan"}',f'--tuningCacheFile={d/"tuning.json"}',
             f'--loadInputs={NAMES[0]}:{physical}','--warmUp=500','--duration=0','--iterations=150']
        # Aucun filtre built-in : les paddings HWC8 ne font pas partie de l'oracle logique.
        # Les mesures internes du builder ne constituent PAS une qualification de débit.
        require(not any(any(str(arg).startswith(x) for x in ('--loadRefOutputs','--refPair','--timingCacheFile','--continue'))
                        for arg in cmd), 'cache de tactiques ou oracle intégré inattendu')
        error=None
        try:
            cmd=list(map(str,cmd)); env=runtime_environment(LIB)
            write(d/'tuner.command.json',cmd)
            write(d/'tuner.runtime.json',{'LD_LIBRARY_PATH':env['LD_LIBRARY_PATH'],'version':VERSION})
            # Le tuner crée ses propres enfants : en cas de dépassement du délai,
            # arrêter le groupe lancé par ce banc avant de rendre le verrou GPU.
            with (d/'tuner.log').open('w') as log:
                rc=run_group(cmd,d,env,log,timeout+90,root)
            with (d/'tuner.log').open() as log:
                banner=''.join(log.readline() for _ in range(5))
            require(f'[TensorRT v{VERSION}]' in banner,'runtime tuné inattendu')
            require(rc==0,f'tuner terminé rc={rc}')
        except (subprocess.SubprocessError,RuntimeError,OSError) as e: error=str(e)
        cache=d/'tuning.json'
        records=[json.loads(line) for line in cache.read_text().splitlines() if line.strip()] if cache.exists() else []
        trials=[r for r in records if 'iter' in r]; require(len(trials)<=count,'nombre de routes supérieur au budget')
        for r in saved_routes(d,records):
            plan=d/f'tuned.plan.iter{r["iter"]}'
            key=f'{label}-route-{r["iter"]:02d}'
            candidates[key]=plan
            routes.append({'label':key,'sha':digest(plan),'route':r['build_route'],'tuner_record':r})
        write(d/'campaign-summary.json',{'expected':count,'attempted':len(trials),'saved':sum(k.startswith(label) for k in candidates),'error':error})
        budget(root)
    write(out/'routes.json',routes)
    return candidates


def telemetry():
    fields='name,driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used,utilization.gpu'
    return subprocess.run(['nvidia-smi',f'--query-gpu={fields}','--format=csv,noheader,nounits'],
                          capture_output=True,text=True,check=True,timeout=15).stdout.strip()


def timing(plan,physical,folder,label,iterations,warmup,root):
    require_not_playing()
    folder.mkdir(exist_ok=True,parents=True)
    times=folder/f'{label}.times.json'
    gpu_before=telemetry()
    runtime_group_command([TRT,f'--loadEngine={plan}','--device=0',f'--loadInputs={NAMES[0]}:{physical}',
                     '--useCudaGraph',f'--warmUp={warmup}','--duration=0',f'--iterations={iterations}',
                     '--percentile=50,95,99',f'--exportTimes={times}'],folder,label,root,timeout=120)
    require('Successfully captured CUDA graph' in (folder/f'{label}.log').read_text(),'capture CUDA Graph absente')
    value=np.array([r['computeMs'] for r in json.loads(times.read_text())])
    require(len(value)>=iterations and np.isfinite(value).all() and (value>0).all(),'temps incomplets')
    p50,p95,p99=map(float,np.quantile(value,[.5,.95,.99]))
    return {'p50':p50,'p95':p95,'p99':p99,'samples':len(value),'plan_sha':digest(plan),
            'gpu_before':gpu_before,'gpu_after':telemetry()}


def wins(a,b):
    p50,p95=(100*(1-b[k]/a[k]) for k in ('p50','p95'))
    return {'p50_gain_percent':p50,'p95_gain_percent':p95,'eligible':bool(p50>=5 and p95>=5 and b['p99']<=a['p99'])}


def abba(plan,physical,out,root):
    rows=[]; rounds=[]
    for cycle in range(2):
        for i,kind in enumerate(('A','B','B','A')):
            result=timing(BASE if kind=='A' else plan,physical,out,f'{cycle}-{i}-{kind}',1000,1000,root)
            rows.append({'cycle':cycle,'kind':kind,**result}); write(out/'abba.json',rows)
        local=rows[-4:]
        aggregate=lambda k:{v:float(np.median([r[v] for r in local if r['kind']==k])) for v in ('p50','p95','p99')}
        a,b=aggregate('A'),aggregate('B'); rounds.append({'A':a,'B':b,**wins(a,b)})
    return {'rounds':rounds,'eligible':all(r['eligible'] for r in rounds)}


def run(out):
    require(not out.exists(),'nouveau dossier de résultats requis')
    require(shutil.disk_usage(out.parent).free>=120*1024**2,'espace temporaire <120 MiB')
    out.mkdir(parents=True); preflight(out)
    result={'eligible':False,'schedule':'GPU unique / ABBA'}
    with essai_exclusif(), project_gpu_lock(), tempfile.TemporaryDirectory(dir=out,prefix='input-') as td:
        require_not_playing()
        result['gpu_before']=telemetry()
        try:
            report=inspect(BASE,out/'baseline',out); write(out/'baseline/inspection.json',report)
            baseline=validate(out/'baseline-parity',{'baseline':BASE},out)['baseline']
            require(baseline['eligible'],'témoin HWC8 différent de la preuve initiale')
            physical=Path(td)/'first013.hwc8.f16'
            for row,_,packed in inputs():
                if row['label']==str(FIRST013): packed.tofile(physical)
            require(digest(physical)==prior()['cases'][-1]['plans']['hwc8-115']['input']['sha256'],'entrée timing physique différente')
            budget(out)
            candidates=tune(out/'campaigns',physical,out)
            admissible={}; inspection={}
            for label,plan in candidates.items():
                try:
                    inspection[label]=inspect(plan,out/'inspection'/label,out); admissible[label]=plan
                except (RuntimeError,OSError,subprocess.SubprocessError,ValueError) as e: inspection[label]={'error':str(e)}
            write(out/'inspection.json',inspection)
            if not admissible: result['reason']='aucun candidat au contrat HWC8'; return
            parity=validate(out/'candidate-parity',admissible,out)
            good={k:v for k,v in admissible.items() if parity[k]['eligible'] and digest(v)!=digest(BASE)}
            if not good: result['reason']='aucune route distincte admissible'; return
            screen={}; a=timing(BASE,physical,out/'screen','baseline',300,500,out)
            for label,plan in good.items():
                b=timing(plan,physical,out/'screen',label,300,500,out)
                screen[label]={'baseline':a,'candidate':b,**wins(a,b)}
                write(out/'screen/decision.json',screen)
            winners=[n for n,r in screen.items() if r['eligible']]
            if not winners: result['reason']='aucune présélection p50/p95 ≥5%'; return
            best=min(winners,key=lambda k:(screen[k]['candidate']['p50'],screen[k]['candidate']['p95']))
            result['chosen']=best; result['abba']=abba(good[best],physical,out/'abba',out); result['eligible']=result['abba']['eligible']
            result['reason']='admissible tête seule, aucune promotion' if result['eligible'] else 'ABBA p50/p95/p99 refusé'
        except BaseException as error:
            result['reason']='arrêt sur erreur/contrat non attesté'; result['error']=repr(error)
            if isinstance(error,ProcessGroupCleanupError): result['gpu_group_cleanup_proven']=False
            raise
        finally:
            try:
                if result.get('gpu_group_cleanup_proven') is not False: result['gpu_after']=telemetry()
            finally:
                write(out/'decision.json',result)
                try:
                    result['retained_with_input_bytes']=budget(out)
                    write(out/'decision.json',result)
                    budget(out)  # Le rapport final lui-même doit respecter le budget.
                except ArtifactBudgetExceeded as error:
                    result['artifact_budget_error']=str(error)
                    write(out/'decision.json',result)
                    # Conserver le diagnostic primaire (notamment un groupe non drainé).
                    if 'error' not in result: raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('preflight','run','worker')); parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--request',type=Path); args=parser.parse_args(); out=args.out.resolve()
    if args.mode=='preflight':
        out.mkdir(exist_ok=True,parents=True); preflight(out)
    elif args.mode=='run': run(out)
    else: gpu_worker(out,args.request)


if __name__=='__main__': main()
