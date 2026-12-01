#!/usr/bin/env python3
"""Un seul plan marqué, même recette stock 11.5. Aucun GPU sans autorisation future explicite."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from prepare import HERE,UP,ROOT,sha,need,SOURCE_SHA,STOCK_F,STOCK_P,STOCK_OUT,FLOW_SHAPE,P_SHAPE

# Les modules originaux ont leurs chemins/reçus historiques intacts; surcharge
# des paramètres uniquement dans ce processus privé, aucun patch du harness ancien.
sys.path.insert(0,str(UP))
_spec=importlib.util.spec_from_file_location('orig_stock_capture',UP/'capture_stock.py')
orig=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(orig)
from indexed_callbacks import verify_callbacks
from replay_indexed import check_graphics
import replay_indexed as replay

WORK=Path('/dev/shm/kirari-gmflow-propagation-marked-v1');CASES=('real-ab',)
STOCK_LOGITS='/flownet/upsampler/upsampler.2/Conv_output_0';TAPS={STOCK_F:('fine-flow.f16',FLOW_SHAPE),STOCK_P:('local-probabilities.f16',P_SHAPE),
           STOCK_OUT:('pre-flow.f16',FLOW_SHAPE),STOCK_LOGITS:('logits.f16',(2,144,72,120))}
orig.PATH=WORK;orig.CASES=CASES;orig.TAPS=TAPS;replay.WORK=WORK


def dump(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2);f.write('\n')


def infer_cmd(case):return [v.replace('--saveAllDebugTensors=summary','--saveAllDebugTensors=summary,raw') for v in orig.infer_cmd(case)]


def preflight():
    prev=json.loads((UP/'attribution-real-ab-v1.json').read_text());need(prev['stock_all_bindings_identical'] and prev['stop_low_cost_head'],'attribution amont non établie')
    ids=orig.identity();need(ids['model_sha256']==SOURCE_SHA,'source différente')
    return {'identity':ids,'argv_build':orig.build_cmd(),'argv_real_ab':infer_cmd('real-ab'),'stock_prior_taps':{n:prev['indexed_callbacks'][n]['shared_sha256'] for n in (STOCK_OUT,STOCK_LOGITS)},'gpu':False}


def execute(pre,out):
    need(not WORK.exists() and not out.exists() and out.parent.resolve()==HERE,'sortie neuve; pas de reroll')
    report={'status':'stopped','stock_source_sha256':SOURCE_SHA,'stock_plan_sha256':orig.PLAN_SHA,'cases':{},'gpu_attempted':False}
    try:
        with orig.split.gpu_lock(quiet=False):
            with tempfile.TemporaryFile(prefix='gmflow-propagation-quota.',dir='/dev/shm') as f:os.posix_fallocate(f.fileno(),0,256*1024**2)
            need(shutil.disk_usage('/dev/shm').free>=512*1024**2,'scratch insuffisant')
            orig.prepare(HERE/'marked-prepared-v1.json');check_graphics()
            smi=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,driver_version','--format=csv,noheader'],text=True,timeout=10).strip()
            need([v.strip() for v in smi.split(',')]==[orig.RTX,orig.DRIVER],'RTX/pilote différent')
            (WORK/'capture.start').open('x').close();report['gpu_attempted']=True
            need(orig.build_cmd()==pre['argv_build'] and infer_cmd('real-ab')==pre['argv_real_ab'],'commande changée')
            orig.run(WORK,'build',orig.build_cmd(),180);report['plan_sha256']=sha(WORK/'marked.engine')
            need(orig.load_contract(WORK/'builder.layers.json')[0]==orig.load_contract(orig.AUDIT/'actual.layers.json')[0],'contrat plan changé')
            case='real-ab';d=WORK/case;d.mkdir();orig.run(d,'infer',infer_cmd(case),60)
            expected=pre['identity']['cases'][case];checks={}
            for role,shape in {**orig.OUTPUTS,'frames':orig.SHAPE}.items():
                file=d/orig.raw_filename(role,'input' if role=='frames' else 'output',shape)
                want=expected['input_sha256'] if role=='frames' else expected['output_sha256'][role]
                checks[role]={'actual':sha(file) if file.is_file() and file.stat().st_size==math.prod(shape)*2 else None,'expected':want}
            dump(d/'identity.json',checks);need(all(v['actual']==v['expected'] for v in checks.values()),'binding réel changé par instrumentation')
            need(orig.load_contract(d/'actual.layers.json')[0]==orig.load_contract(orig.AUDIT/'actual.layers.json')[0],'contrat I/O changé')
            rows=json.loads((d/'tensor_summary.json').read_text())['tensors'];dump(d/'raw-inventory.json',{p.name:sha(p) for p in d.glob('*.raw') if p.is_file()})
            callbacks=verify_callbacks(d,rows,TAPS)
            for n,want in pre['stock_prior_taps'].items():need(callbacks[n]['shared_sha256']==want,'ancien tap stock changé '+n)
            dump(d/'callback-receipt.json',callbacks);report['cases'][case]={'bindings_bit_identical':True,'callbacks':callbacks}
            need(sha(WORK/'marked.engine')==report['plan_sha256'] and sha(orig.PLAN)==orig.PLAN_SHA and orig.identity()==pre['identity'],'plan/recette changé')
        report['status']='completed'
    except BaseException as e:report['reason']=str(e)
    dump(out,report);return report['status']=='completed'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--owner-authorized',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    need(not a.execute or a.owner_authorized and a.out,'nouvelle réservation spécifique de plan marqué nécessaire')
    pre=preflight();print('CPU preflight PASS, aucun GPU démarré',flush=True)
    if a.execute:raise SystemExit(0 if execute(pre,a.out.resolve()) else 3)
    if a.out:need(a.out.parent.resolve()==HERE and not a.out.exists(),'reçu préflight neuf');dump(a.out,pre)


if __name__=='__main__':main()
