#!/usr/bin/env python3
"""One future marked build/replay for Add28; workspace scratch, never GPU by default."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from prepare_add import HERE,PREV,ROOT,WORK,TAPS,SOURCE_SHA,sha,need
_spec=importlib.util.spec_from_file_location('propagation_capture',PREV/'capture_stock.py')
_prop=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_prop)
orig,replay,verify_callbacks=_prop.orig,_prop.replay,_prop.verify_callbacks

orig.PATH=WORK;orig.CASES=('real-ab',);orig.TAPS=TAPS;replay.WORK=WORK


def dump(path,v):
    with path.open('x') as f:json.dump(v,f,indent=2);f.write('\n')


def infer():return [v.replace('--saveAllDebugTensors=summary','--saveAllDebugTensors=summary,raw') for v in orig.infer_cmd('real-ab')]


def preflight():
    cause=json.loads((PREV/'attribution-stock-arithmetic-real-ab-v1.json').read_text());need(cause['status']=='completed' and cause['decision']=='fine-flow-dominant under fixed stock arithmetic','cause précédente absente')
    prev=json.loads((PREV/'stock-capture-v1.json').read_text());need(prev['status']=='completed','stock précédent absent')
    ids=orig.identity();old=json.loads((PREV/'stock-preflight-v1.json').read_text())['identity'];need(ids==old,'source/recette réelle changée')
    cb=prev['cases']['real-ab']['callbacks'];directory=Path('/dev/shm/kirari-gmflow-propagation-marked-v1/real-ab')
    old_taps={n:cb[n]['shared_sha256'] for n in list(TAPS)[2:]}
    for n,d in old_taps.items():need(sha(directory/TAPS[n][0])==d,'ancien tap modifié '+n)
    return {'identity':ids,'argv_build':orig.build_cmd(),'argv_infer':infer(),'old_taps':old_taps,'gpu':False,'scratch':str(WORK)}


def execute(pre,out):
    need(not out.exists() and not WORK.exists() and out.parent.resolve()==HERE,'reçu/scratch neuf, aucun reroll')
    report={'status':'stopped','stock_source_sha256':SOURCE_SHA,'stock_plan_sha256':orig.PLAN_SHA,'cases':{},'gpu_attempted':False}
    try:
        with orig.split.gpu_lock(quiet=False):
            need(shutil.disk_usage(WORK.parent).free>=512*1024**2,'scratch workspace insuffisant')
            with tempfile.TemporaryFile(prefix='kirari-add28-quota.',dir=WORK.parent) as f:os.posix_fallocate(f.fileno(),0,256*1024**2)
            orig.prepare(HERE/'marked-prepared-v1.json');(WORK/'tmp').mkdir();os.environ['TMPDIR']=str(WORK/'tmp')
            replay.check_graphics();smi=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,driver_version','--format=csv,noheader'],text=True,timeout=10).strip()
            need([x.strip() for x in smi.split(',')]==[orig.RTX,orig.DRIVER],'RTX/pilote changé')
            (WORK/'capture.start').open('x').close();report['gpu_attempted']=True
            need(orig.build_cmd()==pre['argv_build'] and infer()==pre['argv_infer'],'commande changée')
            orig.run(WORK,'build',orig.build_cmd(),180);report['plan_sha256']=sha(WORK/'marked.engine')
            need(orig.load_contract(WORK/'builder.layers.json')[0]==orig.load_contract(orig.AUDIT/'actual.layers.json')[0],'contrat builder changé')
            d=WORK/'real-ab';d.mkdir();orig.run(d,'infer',infer(),60);want=pre['identity']['cases']['real-ab'];checks={}
            for n,shape in {**orig.OUTPUTS,'frames':orig.SHAPE}.items():
                p=d/orig.raw_filename(n,'input' if n=='frames' else 'output',shape)
                checks[n]={'actual':sha(p) if p.is_file() and p.stat().st_size==math.prod(shape)*2 else None,
                           'expected':want['input_sha256'] if n=='frames' else want['output_sha256'][n]}
            dump(d/'identity.json',checks);need(all(v['actual']==v['expected'] for v in checks.values()),'binding réel changé')
            need(orig.load_contract(d/'actual.layers.json')[0]==orig.load_contract(orig.AUDIT/'actual.layers.json')[0],'contrat I/O changé')
            rows=json.loads((d/'tensor_summary.json').read_text())['tensors'];dump(d/'raw-inventory.json',{p.name:sha(p) for p in d.glob('*.raw') if p.is_file()})
            cb=verify_callbacks(d,rows,TAPS)
            for n,want in pre['old_taps'].items():need(cb[n]['shared_sha256']==want,'ancien tap stock changé '+n)
            dump(d/'callback-receipt.json',cb);report['cases']['real-ab']={'bindings_bit_identical':True,'callbacks':cb}
            need(sha(WORK/'marked.engine')==report['plan_sha256'] and sha(orig.PLAN)==orig.PLAN_SHA and orig.identity()==pre['identity'],'plan/source modifié')
            orig.bound()
        report['status']='completed'
    except BaseException as e:report['reason']=str(e)
    dump(out,report);return report['status']=='completed'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--owner-authorized',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    need(not a.execute or a.owner_authorized and a.out,'nouvelle réservation GPU explicite requise')
    pre=preflight();print('CPU preflight Add28 stock PASS; aucun GPU',flush=True)
    if a.execute:raise SystemExit(0 if execute(pre,a.out.resolve()) else 3)
    if a.out:need(a.out.parent.resolve()==HERE and not a.out.exists(),'reçu préflight neuf');dump(a.out,pre)


if __name__=='__main__':main()
