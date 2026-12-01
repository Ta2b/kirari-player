#!/usr/bin/env python3
"""One marked stock GMFlow plan, two cases, stop at first changed binding; never reroll."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from capture_reference import M3, MANIFEST_SHA, SOURCE_SHA, STOCK_FLOW, STOCK_LOGITS, sha
from prepare_cut import HERE, ROOT, FLOW_SHAPE, LOGIT_SHAPE

sys.path.insert(0, str(ROOT/'tools/bench/span_native'))
from gmflow_m3 import SHAPE, OUTPUTS, raw_filename, load_contract

SPEC = importlib.util.spec_from_file_location('split_helpers', HERE.parents[1]/'gmfss-ifnet-gridnet-split/run.py')
split = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(split)
PROFILE=Path('/dev/shm/kirari-gmfss-fullf32-fullcold-py_js3zj/profil/.cache/kirari')
SOURCE=PROFILE/'modeles/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62-natif1-576x960-3a97c5c7739732c7-flow.onnx'
PLAN=PROFILE/'engines/aji-v3-b4e5834c7ec80f28a24868bb572db10e84f1151595f25e73a306e03e476bfa7d.engine'
PLAN_SHA='2a9fe9d6bbfe46e8d07fa8baf58236033f2c7793ba095331ad24d6f2b77fea9d'
CACHE=PROFILE/'engines/aji-timing-2119d14b417fa9b5.cache'
ENGINE=split.RUNTIME/'trtexec'
ENGINE_SHA='af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85'
AUDIT=HERE.parent/'gmflow-fullcold-audit-v2'
PATH=Path('/dev/shm/kirari-gmflow-markdebug-v1')
CASES=('real-ab','mire-translation')
TAPS={STOCK_FLOW:('pre-flow.f16',FLOW_SHAPE),STOCK_LOGITS:('logits.f16',LOGIT_SHAPE)}
RTX='GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31'
DRIVER='620.70.06'
MIB=1024**2


def require(ok, why):
    if not ok: raise RuntimeError(why)


def dump(path, value):
    with path.open('x') as f: json.dump(value,f,indent=2);f.write('\n')


def bound():
    require(sum(p.stat().st_size for p in PATH.rglob('*') if p.is_file())<=256*MIB,
            'scratch >256 MiB : arrêt sans nouvelle tentative')


def build_cmd():
    # Same actual builder arguments and defaults; only private paths and markDebug added.
    return [str(ENGINE),f'--onnx={PATH}/stock.onnx',f'--saveEngine={PATH}/marked.engine',
            '--device=0','--stronglyTyped','--skipInference','--tilingOptimizationLevel=0',
            '--profilingVerbosity=detailed',f'--exportLayerInfo={PATH}/builder.layers.json',
            f'--timingCacheFile={PATH}/private-timing.cache',f'--markDebug={",".join(TAPS)}']


def infer_cmd(case):
    return [str(ENGINE),f'--loadEngine={PATH}/marked.engine',f'--loadInputs=frames:{M3/case/"input.f16"}',
            '--warmUp=0','--duration=0','--iterations=1','--dumpRawBindingsToFile',
            '--saveDebugTensors='+','.join(f'{name}:{spec[0]}' for name,spec in TAPS.items()),
            '--saveAllDebugTensors=summary',f'--exportLayerInfo={PATH/case}/actual.layers.json']


def identity():
    require(sha(SOURCE)==SOURCE_SHA and sha(PLAN)==PLAN_SHA and PLAN.stat().st_size==19694508,'stock identité')
    require(sha(ENGINE)==ENGINE_SHA and sha(M3/'manifest.json')==MANIFEST_SHA,'trtexec ou M3 identité')
    runtime=split.runtime_identity()
    manifest=json.loads((M3/'manifest.json').read_text())
    baseline={}
    for case in CASES:
        r=json.loads((AUDIT/case/'metrics.json').read_text());inp=M3/case/'input.f16'
        require(set(r)==set(OUTPUTS) and sha(inp)==manifest['cases'][case]['input_sha256'],'oracle/bindings identité')
        baseline[case]={'input_sha256':sha(inp),'metrics_sha256':sha(AUDIT/case/'metrics.json'),
                        'output_sha256':{n:r[n]['sha256_raw'] for n in OUTPUTS}}
    return {'model_sha256':SOURCE_SHA,'stock_plan_sha256':PLAN_SHA,'trtexec_sha256':ENGINE_SHA,
            'runtime':{str(p):s for p,s in runtime.items()},'cases':baseline,
            'stock_inspector_sha256':sha(AUDIT/'actual.layers.json')}


def prepare(out):
    require(not PATH.exists() and not out.exists() and shutil.disk_usage(PATH.parent).free>=512*MIB,'scratch/reçu existant ou insuffisant')
    ids=identity()
    require(CACHE.stat().st_size==5551555,'cache post-build différent')
    PATH.mkdir(mode=0o700);shutil.copyfile(SOURCE,PATH/'stock.onnx');shutil.copyfile(CACHE,PATH/'private-timing.cache')
    require(sha(PATH/'stock.onnx')==SOURCE_SHA and sha(PATH/'private-timing.cache')==sha(CACHE),'copies privées')
    plan={'scope':'CPU preparation only; one stock-recipe marked build, not identical pre-build timing cache',
          'identity':ids,'timing_cache_post_build_sha256':sha(CACHE),'timing_cache_post_build_bytes':5551555,
          'historical_pre_build_cache_bytes':5538549,'build_argv':build_cmd(),
          'infer_argv':{case:infer_cmd(case) for case in CASES},'limits':{'scratch_mib':256,'file_mib':128,'build_s':180,'case_s':60},
          'gpu_executed':False}
    dump(PATH/'prepared.json',plan);dump(out,plan);bound()


def run(directory,label,cmd,timeout):
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    for n in ('LD_PRELOAD','LD_AUDIT','LD_DEBUG','LD_DEBUG_OUTPUT'):env.pop(n,None)
    env.update(LD_LIBRARY_PATH=f'{split.RUNTIME}:{split.CUDART.parent}',CUDA_VISIBLE_DEVICES='0',
               LD_DEBUG='libs',LD_DEBUG_OUTPUT=str(directory/f'{label}.loader'),CUDA_CACHE_DISABLE='1',
               XDG_CACHE_HOME=str(PATH/'xdg'),CUDA_CACHE_PATH=str(PATH/'cuda'))
    dump(directory/f'{label}.argv.json',cmd)
    with (directory/f'{label}.log').open('xb') as f:
        try: rc=subprocess.run(cmd,cwd=directory,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=timeout,
                               check=False,preexec_fn=lambda:split.limit_file(128)).returncode
        except subprocess.TimeoutExpired: rc=124
    (directory/f'{label}.exit').write_text(f'{rc}\n');bound();require(rc==0,f'{label} exit {rc}')
    loaded=[line.split('calling init:',1)[1].strip() for p in directory.glob(f'{label}.loader.*')
            for line in p.read_text(errors='replace').splitlines() if 'calling init:' in line]
    require([p for p in loaded if p.endswith('/libnvinfer.so.11')]==[str(split.RUNTIME/'libnvinfer.so.11')],f'{label} libnvinfer chargé inattendu')


def verify_case(case,expected):
    d=PATH/case; check={}
    want={**OUTPUTS,'frames':SHAPE}
    for role,shape in want.items():
        p=d/raw_filename(role,'input' if role=='frames' else 'output',shape)
        ref=expected['input_sha256'] if role=='frames' else expected['output_sha256'][role]
        valid=p.exists() and p.stat().st_size==math.prod(shape)*2
        check[role]={'actual':sha(p) if valid else None,'expected':ref}
    dump(d/'identity.json',check)
    require(all(r['actual']==r['expected'] for r in check.values()),f'{case}: binding modifié, attribution interdite')
    require(load_contract(d/'actual.layers.json')[0]==load_contract(AUDIT/'actual.layers.json')[0],f'{case}: contrat I/O changé')
    rows=json.loads((d/'tensor_summary.json').read_text())['tensors']
    require(len(rows)==len(TAPS) and set(x['name'] for x in rows)==set(TAPS),f'{case}: debug summary incomplet ou callbacks multiples')
    taps={}
    for row in rows:
        filename,shape=TAPS[row['name']];p=d/filename
        require(tuple(row['shape'])==shape and row['type']=='HALF' and p.stat().st_size==math.prod(shape)*2,
                f'{case}: debug tensor format différent {row["name"]}')
        taps[filename]=sha(p)
    return {'stock_bindings_bit_identical':True,'binding_checks':check,'tap_sha256':taps}


def capture(out):
    require(not out.exists() and not (PATH/'capture.start').exists(),'capture déjà tentée : pas de reroll')
    prepared=json.loads((PATH/'prepared.json').read_text())
    require(prepared['identity']==identity() and prepared['build_argv']==build_cmd() and
            prepared['infer_argv']=={c:infer_cmd(c) for c in CASES} and sha(PATH/'stock.onnx')==SOURCE_SHA and
            sha(PATH/'private-timing.cache')==prepared['timing_cache_post_build_sha256'],'prévol modifié')
    report={'scope':'diagnostic unique, aucune sélection de tactique/qualité','cases':{},'gpu_attempted':False}
    try:
        with split.gpu_lock(quiet=False):
            smi=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,driver_version','--format=csv,noheader'],text=True,timeout=10).strip()
            require([v.strip() for v in smi.split(',')]==[RTX,DRIVER],f'GPU/pilote inattendu {smi}')
            (PATH/'capture.start').open('x').close();report['gpu_attempted']=True;report['device']=smi
            run(PATH,'build',build_cmd(),180)
            report['marked_plan_sha256']=sha(PATH/'marked.engine')
            require(load_contract(PATH/'builder.layers.json')[0]==load_contract(AUDIT/'actual.layers.json')[0],'builder contrat I/O changé')
            for case in CASES:
                d=PATH/case;d.mkdir();run(d,'infer',infer_cmd(case),60)
                report['cases'][case]=verify_case(case,prepared['identity']['cases'][case])
        report['status']='completed'
    except Exception as e:
        report['status']='stopped';report['reason']=str(e)
    dump(out,report)
    return 0 if report['status']=='completed' else 3


def main():
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group(required=True);m.add_argument('--prepare',action='store_true');m.add_argument('--execute',action='store_true')
    p.add_argument('--owner-authorized',action='store_true');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();require(a.out.resolve().parent==HERE,'reçu hors dossier')
    if a.prepare:prepare(a.out);return 0
    require(a.owner_authorized,'permission GPU propriétaire nécessaire');return capture(a.out)


if __name__=='__main__':sys.exit(main())
