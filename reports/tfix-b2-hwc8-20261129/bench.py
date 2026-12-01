"""B2 TemporalFix Light : une seule ablation HWC8 entrée, CHW sortie, TensorRT 11.3."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT=Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
HOME=Path(__file__).parent
sys.path.insert(0,str(ROOT/'tools/bench/span_native')); sys.path.insert(0,str(ROOT/'tools/bench/zml'))
from qualify_trt_linear import bindings,candidate_eligible,layout,metrics,pack
from serie import essai_exclusif

VERSION=110300
SDK=Path('/home/ta2b/.local/share/kirari/backends/tensorrt/11.3.0.99')
TRT=SDK/'trtexec'
HEADERS=Path('/home/ta2b/ajp-sdk/tensorrt/include')
OLD=ROOT/'build/chantier-nvidia/lot3-tfix-bloc2-tuner-20261128'
PROFILE=ROOT/'build/chantier-nvidia/lot2-drba-reprise-20261128/profil/.cache/kirari'
MODEL=PROFILE/'modeles/temporalfix_s1_v1.1_op18_fp16-fusion1-window-half-540x960-90deed0d4b672c91-bloc2.onnx'
BASE=PROFILE/'engines/aji-v3-effed34c0b584767e19536f7e63a0387296b67135f98f3dce7bc649815191aea.engine'
BASE_INSPECTOR=BASE.with_name(BASE.name+'.layers.json')
INPUT=(6,26,270,480); OUTPUT=(6,11,68,120)
NI='/aligner/blocks.2/Concat_output_0'; NO='/aligner/blocks.2/out_conv/Conv_output_0'
FIRST_CONV='/aligner/blocks.2/conv0/conv0.0/conv0.0.0/Conv'
GROUPS=((0,2),(2,3),(3,11)); ROLE_NAMES=('flow_xy','mask','attributes')
INPUT_LOGICAL=40435200; INPUT_PACKED=49766400; OUTPUT_BYTES=1077120
LOCK=ROOT/'build/chantier-nvidia/rtx.lock'
FIRST002=Path('/tmp/kirari-tfix-s1-b2-conf-first2-20261129')
FIRST013_REF=ROOT/'reports/tfix-s1-conf-capture-first13-20261129.json'
SOURCE=ROOT/'build/lecteur-zml/src/app/models/temporalfix/temporalfix_s1_v1.1_op18_fp16.onnx'
VIDEO=ROOT/'build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv'
RUN_ROOT=None
LIMIT=160*1024**2  # Includes packed input and raw binding dumps while a command runs.


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,value): path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def require(test,reason):
    if not test: raise RuntimeError(reason)


def env():
    value=os.environ.copy(); value.pop('LD_PRELOAD',None)
    value['LD_LIBRARY_PATH']=f'{SDK}:/opt/cuda/lib64'
    value.update({'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'})
    return value


def playing_guard():
    p=subprocess.run(['pgrep','-x','kirari'],capture_output=True,timeout=10)
    require(p.returncode==1,'Kirari actif ou contrôle pgrep indisponible')


@contextmanager
def physical_lock():
    with LOCK.open('rb') as f:
        fcntl.flock(f.fileno(),fcntl.LOCK_EX); yield


def contract(inspector,fmt):
    a,b=bindings(inspector)
    for t,name,shape,want in ((a,NI,INPUT,fmt),(b,NO,OUTPUT,'chw')):
        require(t['Name']==name and tuple(t['Dimensions'])==shape and layout(t)==want and
                t['Location']=='Device' and t['IsShapeInferenceIO'] is False and len(t['ProfileInfo'])==1,'binding FP16 physique inadmissible')
    p=a['ProfileInfo'][0]; require(all(tuple(p[k])==INPUT for k in ('MinShape','OptShape','MaxShape')),'profil non statique')


def quality(actual,oracle):
    require(actual.shape==oracle.shape==OUTPUT,'forme sortie différente')
    return {'whole':metrics(actual,oracle,GROUPS),'supports':[metrics(actual[k:k+1],oracle[k:k+1],GROUPS) for k in range(6)]}


def gate(got,base=None):
    rows=[got['whole'],*got['supports']]
    if not all(not x['nonfinite'] and x['min_psnr_db']>=45. for x in rows): return False
    if base is None: return True
    controls=[base['whole'],*base['supports']]
    return gate(base) and all(candidate_eligible(a,b,45.,GROUPS) for a,b in zip(rows,controls,strict=True))


def synth_cases():
    rows=[]
    for k in (0,1):
        d=OLD/f'pair-{k}'; inp=d/'input.f16'; oracle=d/'oracle.f32'; raw_in,=(d/'baseline').glob('*.input.*.raw'); raw_out,=(d/'baseline').glob('*.output.*.raw')
        require(inp.stat().st_size==INPUT_LOGICAL and oracle.stat().st_size==2*OUTPUT_BYTES and raw_out.stat().st_size==OUTPUT_BYTES,'ancienne taille différente')
        require(sha(inp)==sha(raw_in),'ancienne entrée brute différente')
        ref=np.fromfile(oracle,dtype='<f4').reshape(OUTPUT); old=np.fromfile(raw_out,dtype='<f2').reshape(OUTPUT)
        require(np.isfinite(ref).all() and np.array_equal(ref.astype('<f2'),np.fromfile(d/'reference.f16',dtype='<f2').reshape(OUTPUT)),'ancien oracle FP32 incohérent')
        rec=quality(old,ref); require(gate(rec),'ancien témoin hors garde par rôle/appui')
        rows.append({'label':f'synth-{k}','input':str(inp),'input_sha':sha(inp),'oracle':str(oracle),'oracle_sha':sha(oracle),
                     'old_baseline_sha':sha(raw_out),'old_baseline_quality':rec})
    return rows


def checked_capture(directory,first):
    m=json.loads((directory/'manifest.json').read_text()); require(m['providers']==['CPUExecutionProvider'],'capture non CPU')
    ref=json.loads(FIRST013_REF.read_text())
    require(m['model_sha256']==ref['model_sha256']==sha(SOURCE) and m['video_sha256']==ref['video_sha256']==sha(VIDEO),'source/capture incohérente')
    piece=m['pieces'][NI]; require(piece['role']=='bloc2' and piece['piece_sha256']==sha(MODEL) and tuple(piece['shape'])==INPUT,'pièce B2 inattendue')
    window,=m['windows']; require(window['first']==first,'mauvais premier PTS')
    if first==13:
        old,=ref['windows']
        for k in ('first','center','indices','pts','source_half_sha256','window_half_sha256'):
            require(window[k]==old[k],f'fenêtre 13 différente : {k}')
    item=next(x for x in window['inputs'] if x['role']=='bloc2')
    p=directory/item['input']; require(p.stat().st_size==INPUT_LOGICAL and sha(p)==item['input_sha256'],'capture X2 invalide')
    return {'label':f'real-{first:03d}','input':str(p),'input_sha':sha(p),'capture_manifest_sha':sha(directory/'manifest.json'),
            'window_half_sha':window['window_half_sha256'],'pts':window['pts']}


def preflight(out):
    old=json.loads((OLD/'sha256.json').read_text())
    for p in (TRT,MODEL,BASE,BASE_INSPECTOR): require(sha(p)==old[str(p)],f'identité témoin différente : {p}')
    contract(BASE_INSPECTOR,'chw')
    import onnx
    source=onnx.load(MODEL)
    # Dérivé historique : metadata de shape de la sortie absente mais TensorRT
    # et ONNX shape inference calculent la forme statique. Ne pas réécrire le poids.
    raw_output_shape=source.graph.output[0].type.tensor_type.HasField('shape')
    m=onnx.shape_inference.infer_shapes(source); onnx.checker.check_model(m)
    for i,(name,shape) in zip([*m.graph.input,*m.graph.output],((NI,INPUT),(NO,OUTPUT)),strict=True):
        require(i.name==name and i.type.tensor_type.elem_type==onnx.TensorProto.FLOAT16 and tuple(d.dim_value for d in i.type.tensor_type.shape.dim)==shape,'ONNX I/O différent')
    out.mkdir(exist_ok=True,parents=True)
    report={'hashes':{str(p):sha(p) for p in (TRT,MODEL,BASE,BASE_INSPECTOR,SOURCE,VIDEO,HOME/'verify_pitch.cpp')},
            'cases':[*synth_cases(),checked_capture(FIRST002,2)],'first013_preparation_required':True,
            'role_groups':dict(zip(ROLE_NAMES,GROUPS)),'input_bytes':{'chw':INPUT_LOGICAL,'hwc8':INPUT_PACKED,'extra':INPUT_PACKED-INPUT_LOGICAL},
            'output_bytes_both':OUTPUT_BYTES,'expected_pitches':{'A':[0,0],'B':[32,0]},
            'onnx_raw_output_shape_declared':raw_output_shape,'onnx_inferred_checked':True,
            'runtime':VERSION,'builder':5,'tiling':3,'acceptance':'≥45dB per support/role, relative unchanged; direct first conv; no named input/extra reformat; 2 ABBA p50/p95 ≥5%, p99 nondegraded'}
    write(out/'preflight.json',report)
    return report


def prepare_real(out):
    require(not out.exists(),'nouveau dossier CPU requis'); out.mkdir(parents=True)
    second=out/'first013'
    command=[sys.executable,str(ROOT/'tools/bench/span_native/prepare_tfix_block_inputs.py'),'--model',str(SOURCE),
             '--piece',str(MODEL),'--video',str(VIDEO),'--out',str(second),'--first','13','--width','960','--height','540','--threads','2','--execute']
    cpu_env=env(); cpu_env['CUDA_VISIBLE_DEVICES']=''; write(out/'capture.command.json',command)
    with (out/'capture.log').open('w') as log: subprocess.run(command,env=cpu_env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
    rows=[checked_capture(FIRST002,2),checked_capture(second,13)]
    import onnxruntime as ort
    from justesse_cpu import fp32
    opts=ort.SessionOptions(); opts.intra_op_num_threads=2; opts.inter_op_num_threads=1
    s=ort.InferenceSession(fp32.promoted_bytes(str(MODEL)),opts,providers=['CPUExecutionProvider'])
    require(s.get_providers()==['CPUExecutionProvider'] and [(x.name,tuple(x.shape),x.type) for x in s.get_inputs()]==[(NI,INPUT,'tensor(float)')] and
            [(x.name,tuple(x.shape),x.type) for x in s.get_outputs()]==[(NO,OUTPUT,'tensor(float)')],'oracle contract')
    for row in rows:
        x=np.fromfile(row['input'],dtype='<f2').reshape(INPUT)
        (y,)=s.run([NO],{NI:x.astype(np.float32)})
        require(y.dtype==np.float32 and y.shape==OUTPUT and np.isfinite(y).all(),'oracle B2 invalide')
        p=out/f'{row["label"]}.oracle.f32'; y.astype('<f4',copy=False).tofile(p); row.update(oracle=str(p),oracle_sha=sha(p))
    write(out/'manifest.json',{'model_sha':sha(MODEL),'ort':ort.__version__,'providers':s.get_providers(),'cases':rows})


def budget():
    if RUN_ROOT is None: return
    total=0
    for p in RUN_ROOT.rglob('*'):
        try:
            if p.is_file(): total+=p.stat().st_size
        except FileNotFoundError:
            continue
    require(total<=LIMIT,f'budget artefacts 160 MiB dépassé ({total} octets)')


def group_exists(pgid):
    try: os.killpg(pgid,0)
    except ProcessLookupError: return False
    return True


def wait_group_gone(child,seconds):
    deadline=time.monotonic()+seconds
    while True:
        child.poll()
        if not group_exists(child.pid): return True
        if time.monotonic()>=deadline: return False
        time.sleep(.05)


def terminate_group(child):
    if wait_group_gone(child,0): return
    for sig,seconds in ((signal.SIGTERM,3),(signal.SIGKILL,10)):
        try: os.killpg(child.pid,sig)
        except ProcessLookupError:
            child.poll(); return
        if wait_group_gone(child,seconds): return
    raise RuntimeError(f'nettoyage PGID {child.pid} non prouvé ; arrêt total, vérifier GPU')


def invoke(cmd,d,label,cwd=None,check_version=True,timeout=120):
    playing_guard(); d.mkdir(exist_ok=True,parents=True); cmd=list(map(str,cmd)); write(d/f'{label}.command.json',cmd)
    log=d/f'{label}.log'
    budget()
    with log.open('w') as f:
        child=subprocess.Popen(cmd,cwd=cwd or d,env=env(),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            deadline=time.monotonic()+timeout
            while True:
                left=deadline-time.monotonic()
                if left<=0: raise subprocess.TimeoutExpired(cmd,timeout)
                try: rc=child.wait(timeout=min(.5,left))
                except subprocess.TimeoutExpired:
                    budget(); continue
                require(not group_exists(child.pid),f'leader sorti, groupe {child.pid} encore présent')
                budget()
                if rc: raise subprocess.CalledProcessError(rc,cmd)
                break
        except BaseException:
            terminate_group(child)
            raise
    require(not check_version or '[TensorRT v110300]' in log.read_text(),'runtime TRT 11.3 non attesté')
    return log


def compile_probe(out):
    cmd=['g++','-std=c++20','-O3','-I',str(HEADERS),'-I','/opt/cuda/include',str(HOME/'verify_pitch.cpp'),
         '-L',str(SDK),f'-Wl,-rpath,{SDK}','-l:libnvinfer.so.11','-o',str(out/'verify-pitch')]
    write(out/'probe.command.json',cmd)
    with (out/'probe.compile.log').open('w') as f: subprocess.run(cmd,env=env(),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
    links=subprocess.check_output(['ldd',str(out/'verify-pitch')],env=env(),text=True); (out/'probe.libs.log').write_text(links)
    require(str(SDK/'libnvinfer.so.11') in links and 'not found' not in links,'probe mauvais runtime')


def candidate_build(out):
    d=out/'candidate'; d.mkdir(); plan=d/'model.plan'; inspector=d/'build.layers.json'
    # Même builder 5/3 fortement typé FP16 que le plan de production. Pas de route/tuner ni cache ancien.
    invoke([TRT,f'--onnx={MODEL}','--device=0','--builderOptimizationLevel=5','--tilingOptimizationLevel=3','--inputIOFormats=hwc8',
            '--outputIOFormats=chw','--profilingVerbosity=detailed',f'--saveEngine={plan}',f'--exportLayerInfo={inspector}',
            f'--timingCacheFile={d/"new.timing.cache"}','--skipInference'],d,'build',timeout=300)
    contract(inspector,'hwc8'); return plan,inspector


def no_input_copy(inspector):
    layers=json.loads(inspector.read_text())['Layers']
    first=layers[0]
    require(first['LayerType']=='CaskConvolution' and FIRST_CONV in first['Name'] and any(x['Name']==NI for x in first['Inputs']),
            'première convolution ne lit pas directement le binding HWC8')
    copies=[x for x in layers if x['LayerType']=='Reformat' or ('copy' in x['Name'].lower() and x['LayerType']!='NoOp')]
    require(all(x is layers[-1] and any(a['Name']==NO for a in x['Outputs']) for x in copies) and len(copies)<=1,
            'reformat/copie supplémentaire dans Inspector')
    require(not any(x['LayerType']=='Shuffle' for x in layers),'shuffle supplémentaire dans Inspector')
    old_noops={x['Name'] for x in json.loads(BASE_INSPECTOR.read_text())['Layers'] if x['LayerType']=='NoOp'}
    require(all(x['Name'] in old_noops for x in layers if x['LayerType']=='NoOp'),'nouveau NoOp de disposition')
    return {'layers':len(layers),'first':first['Name'],'tactic':first.get('TacticName'),'copy_layers':[x['Name'] for x in copies]}


def convolution_signature(inspector):
    return [(x['Name'],x.get('TacticName')) for x in json.loads(inspector.read_text())['Layers'] if x['LayerType']=='CaskConvolution']


def infer(plan,fmt,row,out):
    inp=Path(row['input']); require(sha(inp)==row['input_sha'],'entrée changée')
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='raw-') as td:
        raw=Path(td)
        if fmt=='hwc8':
            value=pack(np.fromfile(inp,dtype='<f2').reshape(INPUT),'hwc8')
            require(value.nbytes==INPUT_PACKED and not np.any(value[...,26:].view(np.uint16)),'padding entrée non nul')
            inp=raw/'packed.f16'; value.tofile(inp)
        inspector=out/'layers.json'
        invoke([TRT,f'--loadEngine={plan}','--device=0',f'--loadInputs={NI}:{inp}','--warmUp=0','--duration=0','--iterations=1',
                '--dumpRawBindingsToFile',f'--exportLayerInfo={inspector}'],out,'infer',cwd=raw)
        contract(inspector,fmt)
        a,=raw.glob('*.input.*.raw'); b,=raw.glob('*.output.*.raw')
        require(a.stat().st_size==(INPUT_PACKED if fmt=='hwc8' else INPUT_LOGICAL) and sha(a)==sha(inp),'binding physique lu différent')
        require(b.stat().st_size==OUTPUT_BYTES,'Y2 CHW physique inadmissible')
        return np.fromfile(b,dtype='<f2').reshape(OUTPUT),{'input_physical_sha':sha(a),'output_logical_sha':sha(b),'input_bytes':a.stat().st_size,'output_bytes':b.stat().st_size}


def is_reformat(name): return any(k in name.lower() for k in ('reformat','nhwctonchw','nchwtonhwc','copypacked'))


def profile(plan,inp,d):
    d.mkdir(exist_ok=True,parents=True); prefix=d/'nodes'
    log=invoke(['nsys','profile','--trace=cuda','--sample=none','--cpuctxsw=none','--cuda-graph-trace=node','--export=sqlite',f'--output={prefix}',
                TRT,f'--loadEngine={plan}','--device=0',f'--loadInputs={NI}:{inp}','--warmUp=0','--duration=0','--iterations=16','--useCudaGraph'],d,'profile',timeout=180)
    require('Successfully captured CUDA graph' in log.read_text(),'profil sans graph CUDA')
    db=prefix.with_suffix('.sqlite'); require(db.is_file(),'SQLite nsys manquant')
    with sqlite3.connect(f'file:{db}?mode=ro',uri=True) as conn:
        rows=conn.execute('''SELECT s.value,count(*),count(distinct k.graphNodeId),SUM(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName WHERE k.graphNodeId IS NOT NULL AND k.graphNodeId!=0 GROUP BY s.value''').fetchall()
    require(bool(rows),'trace sans nœuds GPU rejoués')
    data=[{'kernel':name,'count':count,'nodes':nodes,'total_us':float(ns)/1000} for name,count,nodes,ns in rows]
    write(d/'graph-kernels.json',data); return data


def copy_gate(a,b):
    old=[r for r in a if is_reformat(r['kernel'])]; new=[r for r in b if is_reformat(r['kernel'])]
    require(any('copypacked' in r['kernel'].lower() for r in old),'témoin trace sans copie entrée connue')
    require(all('nhwctonchw' in r['kernel'].lower() for r in new),'copie/reformat nommé inattendu dans graphe candidat')
    require(sum(r['nodes'] for r in new)<=sum(r['nodes'] for r in old if 'nhwctonchw' in r['kernel'].lower()),'nœuds conversion sortie supplémentaire')
    old_total=sum(r['nodes'] for r in a); new_total=sum(r['nodes'] for r in b)
    removed=sum(r['nodes'] for r in old if 'nhwctonchw' not in r['kernel'].lower())
    require(removed>0 and new_total<=old_total-removed,'nombre de nœuds ne confirme pas suppression réelle de la copie')
    return {'old':old,'new':new,'old_total_nodes':old_total,'new_total_nodes':new_total,'eligible':True,
            'scope':'nœuds nommés et compte total; le profil combiné ultérieur reste obligatoire'}


def telemetry():
    fields='name,temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used,utilization.gpu,driver_version'
    return subprocess.check_output(['nvidia-smi',f'--query-gpu={fields}','--format=csv,noheader,nounits'],text=True,timeout=15).strip()


def timing(plan,inp,d,label):
    before=telemetry(); samples=d/f'{label}.times.json'
    log=invoke([TRT,f'--loadEngine={plan}','--device=0',f'--loadInputs={NI}:{inp}','--warmUp=1000','--duration=0','--iterations=1000',
                '--useCudaGraph','--percentile=50,95,99',f'--exportTimes={samples}'],d,label,timeout=120)
    require('Successfully captured CUDA graph' in log.read_text(),'chrono sans capture')
    v=np.array([s['computeMs'] for s in json.loads(samples.read_text())]); require(len(v)>=1000 and np.isfinite(v).all() and (v>0).all(),'temps incomplets')
    p50,p95,p99=map(float,np.quantile(v,[.5,.95,.99])); return {'p50':p50,'p95':p95,'p99':p99,'samples':len(v),'before':before,'after':telemetry()}


def compare(a,b):
    p50,p95=(100*(1-b[k]/a[k]) for k in ('p50','p95'))
    return {'gain_p50_pct':p50,'gain_p95_pct':p95,'eligible':bool(p50>=5 and p95>=5 and b['p99']<=a['p99'])}


def run(out,prepared):
    global RUN_ROOT
    require(not out.exists() and shutil.disk_usage(out.parent).free>=180*1024**2,'dossier neuf et réserve 180MiB requis')
    RUN_ROOT=out
    report=preflight(out); compile_probe(out)
    real=json.loads((prepared/'manifest.json').read_text()); require(real['model_sha']==sha(MODEL) and real['providers']==['CPUExecutionProvider'],'oracles CPU non associés')
    require(len(real['cases'])==2 and real['cases'][0]['input_sha']==report['cases'][-1]['input_sha'],'captures réelles insuffisantes')
    require(checked_capture(prepared/'first013',13)['input_sha']==real['cases'][1]['input_sha'],'second X2 différent')
    cases=[*report['cases'][:2],*real['cases']]
    for r in cases: require(sha(Path(r['oracle']))==r['oracle_sha'] and sha(Path(r['input']))==r['input_sha'],'identité oracle/entrée modifiée')
    decision={'eligible':False}
    with essai_exclusif(), physical_lock():
        playing_guard()
        try:
            invoke([out/'verify-pitch',BASE,'chw'],out/'baseline','pitch',check_version=False)
            candidate,inspector=candidate_build(out); invoke([out/'verify-pitch',candidate,'hwc8'],out/'candidate','pitch',check_version=False)
            decision['inspector']=no_input_copy(inspector)
            same_tactics=convolution_signature(BASE_INSPECTOR)==convolution_signature(inspector)
            decision['same_convolution_tactics']=same_tactics
            parity={}
            for row in cases:
                directory=out/'parity'/row['label']; directory.mkdir(parents=True)
                y,ma=infer(BASE,'chw',row,directory/'A'); z,mb=infer(candidate,'hwc8',row,directory/'B')
                ref=np.fromfile(row['oracle'],dtype='<f4').reshape(OUTPUT); qa,qb=quality(y,ref),quality(z,ref)
                if 'old_baseline_sha' in row: require(ma['output_logical_sha']==row['old_baseline_sha'],'témoin synth historique différent')
                identical=bool(np.array_equal(y,z))
                ok=gate(qa) and gate(qb,qa) and (not same_tactics or identical)
                parity[row['label']]={'A':{**ma,'quality':qa},'B':{**mb,'quality':qb},'eligible':bool(ok),'bit_identical':identical}
                write(out/'parity.json',parity)
                require(ok,'garde par support/rôle rouge, aucun chrono')
            # Même input réel pour la trace diagnostique et les ABBA non profilés.
            last=Path(cases[-1]['input'])
            with tempfile.TemporaryDirectory(dir=out,prefix='timing-') as td:
                packed=Path(td)/'first013.hwc8.f16'; value=pack(np.fromfile(last,dtype='<f2').reshape(INPUT),'hwc8')
                require(value.nbytes==INPUT_PACKED and not np.any(value[...,26:].view(np.uint16)),'padding timing'); value.tofile(packed)
                decision['timing_input_sha']={'chw':sha(last),'hwc8':sha(packed)}
                a=profile(BASE,last,out/'profile-A'); b=profile(candidate,packed,out/'profile-B'); decision['profile_gate']=copy_gate(a,b)
                d=out/'abba'; d.mkdir(); rows=[]; cycles=[]
                for cycle in range(2):
                    for i,kind in enumerate(('A','B','B','A')):
                        playing_guard(); result=timing(BASE if kind=='A' else candidate,last if kind=='A' else packed,d,f'{cycle}-{i}-{kind}')
                        rows.append({'cycle':cycle,'kind':kind,**result}); write(d/'raw-summary.json',rows)
                    group=rows[-4:]; median=lambda k:{v:float(np.median([r[v] for r in group if r['kind']==k])) for v in ('p50','p95','p99')}
                    a,b=median('A'),median('B'); cycles.append({'A':a,'B':b,**compare(a,b)})
                decision['cycles']=cycles; decision['eligible']=all(r['eligible'] for r in cycles)
                decision['scope']='B2 isolé, aucune promotion produit; glue2/B2/conf_prepare puis fenêtre complète à qualifier'
        except Exception as error:
            decision['error']=repr(error); raise
        finally: write(out/'decision.json',decision)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('mode',choices=('preflight','prepare-real','run'))
    parser.add_argument('--out',type=Path,required=True); parser.add_argument('--prepared',type=Path); a=parser.parse_args()
    if a.mode=='preflight': preflight(a.out.resolve())
    elif a.mode=='prepare-real': prepare_real(a.out.resolve())
    else: run(a.out.resolve(),a.prepared.resolve())


if __name__=='__main__': main()
