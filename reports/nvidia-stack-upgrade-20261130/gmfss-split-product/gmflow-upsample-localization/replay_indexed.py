#!/usr/bin/env python3
"""Distinct GMFlow diagnostic: replay the *existing* marked plan, now retaining every indexed raw callback."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import capture_stock as original
from indexed_callbacks import verify_callbacks

OLD = original.PATH
PLAN = OLD / 'marked.engine'
PLAN_SHA = 'd2f2da7dfc2f632dae0b5439b272ef30c9399e104fc7c5de70aebed88ddabdc4'
HISTORICAL_RAW = {'pre-flow.f16':'22387ccff4a680ccab34f4a93d535efbef263034d12b7ccd62a8ba0aa069a12c',
                  'logits.f16':'116149f1884be0430ef0a56f4c31428ea59bd9edfb8312485a71a837890aff63'}
HISTORICAL_SUMMARY = 'c0100058ef8c1be9efd371bd7a18443b32e61d3cacd81b872b838cc1c28664f3'
WORK = original.ROOT / 'build/chantier-nvidia/gmflow-indexed-replay-20261130-v1'
RECEIPT = original.HERE / 'indexed-replay-result-v1.json'
MIB = 1024**2
require, sha, dump = original.require, original.sha, original.dump


def preflight():
    historical = json.loads((original.HERE / 'capture-plan-v1.json').read_text())
    require(original.identity() == historical['identity'], 'identité historique stock/runtime différente')
    require(sha(PLAN) == PLAN_SHA and PLAN.stat().st_size == 19751156, 'plan marqué différent')
    require(sha(OLD/'real-ab/tensor_summary.json')==HISTORICAL_SUMMARY,'résumé historique différent')
    rows = json.loads((OLD / 'real-ab/tensor_summary.json').read_text())['tensors']
    for name, (filename, shape) in original.TAPS.items():
        matching = [row for row in rows if row['name'] == name]
        require(len(matching) == 3 and all(tuple(row['shape']) == shape and row['type'] == 'HALF'
                                           for row in matching), 'historique des trois callbacks différent')
        raw=OLD/'real-ab'/filename
        require(raw.stat().st_size==math.prod(shape)*2 and sha(raw)==HISTORICAL_RAW[filename], 'raw historique différent')
    require(not WORK.exists() and not RECEIPT.exists() and shutil.disk_usage(WORK.parent).free >= 2*1024*MIB,
            'scratch déjà utilisé ou espace insuffisant')
    return historical['identity']


def check_graphics():
    pmon = subprocess.check_output(['nvidia-smi','pmon','-s','u','-d','1','-c','3'],text=True,timeout=8)
    (WORK/'pmon-before.txt').write_text(pmon)
    known = {'kwin_wayland','plasmashell','polkit-kde-auth','Xwayland','Code','Codex'}
    exceptions = {'/opt/brave-bin/brave','/usr/lib/electron42/electron'}
    for line in pmon.splitlines():
        f = line.split()
        if not f or f[0].startswith('#'):
            continue
        require(len(f)>=10 and f[1].isdecimal() and f[2] in ('G','C+G') and f[5] in ('0','-')
                and f[6] in ('0','-'), 'charge calcul ou vidéo concurrente')
        if f[9] not in known:
            proc = Path('/proc') / f[1]
            exe = os.readlink(proc/'exe')
            args = [x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
            if len(args)==1:
                args=shlex.split(args[0])
            require(exe in exceptions and '--type=gpu-process' in args, 'processus graphique non identifié')


def replay(case, expected):
    d = WORK/case
    d.mkdir()
    cmd = [arg.replace('--saveAllDebugTensors=summary','--saveAllDebugTensors=summary,raw')
           if not arg.startswith('--exportLayerInfo=') else f'--exportLayerInfo={d}/actual.layers.json'
           for arg in original.infer_cmd(case)]
    dump(d/'infer.argv.json',cmd)
    env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    for name in ('LD_PRELOAD','LD_AUDIT','LD_DEBUG','LD_DEBUG_OUTPUT'):
        env.pop(name,None)
    env.update(LD_LIBRARY_PATH=f'{original.split.RUNTIME}:{original.split.CUDART.parent}',CUDA_VISIBLE_DEVICES='0',
               LD_DEBUG='libs',LD_DEBUG_OUTPUT=str(d/'infer.loader'),CUDA_CACHE_DISABLE='1',
               XDG_CACHE_HOME=str(WORK/'xdg'),CUDA_CACHE_PATH=str(WORK/'cuda'))
    with (d/'infer.log').open('xb') as f:
        rc=subprocess.run(cmd,cwd=d,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=60,
                          preexec_fn=lambda:original.split.limit_file(128)).returncode
    require(rc==0,f'{case}: infer exit {rc}')
    loaded=[line.split('calling init:',1)[1].strip() for p in d.glob('infer.loader.*')
            for line in p.read_text(errors='replace').splitlines() if 'calling init:' in line]
    require([p for p in loaded if p.endswith('/libnvinfer.so.11')]==[str(original.split.RUNTIME/'libnvinfer.so.11')],
            'runtime effectivement chargé incorrect')
    require([p for p in loaded if p.endswith('/libnvinfer_plugin.so.11')]==[str(original.split.RUNTIME/'libnvinfer_plugin.so.11')]
            and [p for p in loaded if p.endswith('/libcuda.so.1')]==['/usr/lib/libcuda.so.1'], 'plugin/pilote chargé incorrect')
    checks={}
    for role,shape in {**original.OUTPUTS,'frames':original.SHAPE}.items():
        file=d/original.raw_filename(role,'input' if role=='frames' else 'output',shape)
        want=expected['input_sha256'] if role=='frames' else expected['output_sha256'][role]
        checks[role]={'actual':sha(file) if file.is_file() and file.stat().st_size==math.prod(shape)*2 else None,
                      'expected':want}
    dump(d/'identity.json',checks)
    require(all(v['actual']==v['expected'] for v in checks.values()), f'{case}: binding modifié, arrêt')
    require(original.load_contract(d/'actual.layers.json')[0]==original.load_contract(original.AUDIT/'actual.layers.json')[0],
            'contrat Inspector différent')
    rows=json.loads((d/'tensor_summary.json').read_text())['tensors']
    # Archive all named raw hashes before the strict equality guard, including negative evidence.
    raw_inventory={p.name:sha(p) for p in d.glob('*.raw') if p.is_file()}
    dump(d/'raw-inventory.json',raw_inventory)
    result=verify_callbacks(d,rows,original.TAPS)
    if case=='real-ab':
        require(all(HISTORICAL_RAW[file]==result[name]['shared_sha256'] for name,(file,_) in original.TAPS.items()),
                'raw historique final différent')
    dump(d/'callback-receipt.json',result)
    require(sum(p.stat().st_size for p in WORK.rglob('*') if p.is_file()) <= 512*MIB,'scratch >512 MiB')
    return {'bindings_bit_identical':True,'callbacks':result}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-authorized',action='store_true')
    args=parser.parse_args()
    ids=preflight()
    if not args.local_authorized:
        print('CPU preflight PASS; plan exact, aucune exécution GPU')
        return 0
    report={'scope':'replay only, existing marked plan, no builder or performance claim','plan_sha256':PLAN_SHA,'cases':{}}
    try:
        with original.split.gpu_lock(quiet=False):
            WORK.mkdir(mode=0o700)
            check_graphics()
            smi=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,driver_version','--format=csv,noheader'],
                                        text=True,timeout=10).strip()
            require([v.strip() for v in smi.split(',')]==[original.RTX,original.DRIVER],'GPU/pilote différent')
            for case in original.CASES:
                report['cases'][case]=replay(case,ids['cases'][case])
            require(sha(PLAN)==PLAN_SHA,'plan modifié après lecture')
        report['status']='completed'
    except Exception as e:
        report['status']='stopped';report['reason']=str(e)
    dump(RECEIPT,report)
    return 0 if report['status']=='completed' else 3


if __name__=='__main__':
    sys.exit(main())
