#!/usr/bin/env python3
"""A/B RC11 exact p99 TemporalFix confiance; CPU preflight par défaut, GPU uniquement sur réservation."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from prepare_exact import HERE,LAB,ROOT,UP,OUT,STAGE,need,sha
sys.path.insert(0,str(LAB))
import run_conf_reader_abba as bench
from run_conf_reader_nsys import verified_abba
from run_conf_window_p99 import parse_p99,summarize_p99

UUID='GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31';DRIVER='620.70.06'


def preflight():
    p=bench.load(OUT/'receipt.json');need(p['status']=='pass' and not p['gpu'],'relink CPU exact absent')
    hist,rounds,hist_sha=verified_abba(LAB/'conf-reader-abba-20261130')
    argv,original,state,plans,settings,warm,fixture,old_link=bench.seed_information()
    need((argv,plans,fixture,old_link)==(hist['recipe'],hist['plans'],hist['video'],hist['link']),'recette historique différente')
    need(bench.probe_gate(LAB/'conf-probe-ready-20261130/gpu')==hist['gpu_probe_sha256'],'preuve isolée différente')
    need(bench.integrated_gate(LAB/'conf-product-candidate/qualification-run')==hist['historic_52db'],'garde précédente différente')
    stages={k:Path(v['stage']) for k,v in p['stages'].items()}
    sp=bench.load(STAGE.parent/'stage-proof.json');need(sha(STAGE.parent/'stage-proof.json')==p['stock_stage_proof_sha256'],'stage preuve changé')
    for arm,stage in stages.items():
        rec=p['stages'][arm];need(sha(stage/bench.MODULE)==rec['module_sha256'],'module privé changé')
        for n in ('kirari','kirari_backend_vulkan.so'):need(sha(stage/n)==sp['binaries'][n]['sha256'],'app/Vulkan changé')
        for name,row in sp['vendor'].items():need(sha(stage/name)==row['sha256'],'vendor changé')
        for name,digest in sp['models'].items():need(sha(stage/'models'/name)==digest,'modèle changé')
    need(stages['A']!=stages['B'] and p['stages']['A']['module_sha256']!=p['stages']['B']['module_sha256'],'bras identiques')
    seed_sha=sha(original/'shaders.cache');need(seed_sha==hist['shader_seed_sha256'],'shader seed différent')
    out={'relink_receipt_sha256':sha(OUT/'receipt.json'),'historical_report_sha256':hist_sha,'recipe':argv,'plans':plans,
         'shader_seed_sha256':seed_sha,'video':fixture,'stages':p['stages'],'gpu':False}
    return out,original,state,settings,warm,stages


def gate(round_):
    a,b=round_['A'],round_['B'];d=round_['window_delta_pct']
    result={'comparable':round_['comparable'],'p50_gain_min_3pct':d['p50']<=-3.,'p95_gain_min_3pct':d['p95']<=-3.,
            'p99_not_worse':d['p99']<=0.,'visible_fps_not_worse_1pct':b['visible_fps']>=.99*a['visible_fps'],
            'missing_not_worse':b['missing']<=a['missing'],'dropped_not_worse':b['dropped']<=a['dropped']}
    result['passed']=all(result.values());return result


def measure(pre,original,state,settings,warm,stages,a):
    out=a.out.resolve();need(out.parent==HERE and not out.exists() and out.name.startswith('gpu-'),'sortie neuve locale')
    need(shutil.disk_usage(HERE).free>=512*1024**2,'disque insuffisant')
    with ExitStack() as stack:
        for path in bench.LOCKS:
            lock=stack.enter_context(path.open('rb'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for n in ('kirari','nvcc','trtexec','nsys'):need(subprocess.run(['pgrep','-x',n],stdout=subprocess.DEVNULL).returncode==1,'poste non réservé '+n)
        gpu=subprocess.check_output(['nvidia-smi','-i',UUID,'--query-gpu=uuid,name,driver_version','--format=csv'],text=True)
        need(UUID in gpu and DRIVER in gpu and 'NVIDIA GeForce RTX 4070 Ti' in gpu,'RTX/pilote différents')
        out.mkdir();(out/'gpu.csv').write_text(gpu);bench.save(out/'identity.json',pre)
        env0=bench.player_environment(out);env0.pop('LD_PRELOAD',None);env0['KIRARI_AB_RIFE_D1_CRD']='0'
        cache=Path(env0['XDG_CACHE_HOME'])/'kirari';cache.parent.mkdir(parents=True)
        subprocess.run(['cp','-a','--reflink=always',str(original),str(cache)],check=True);need(bench.cache_snapshot(cache)==state,'clone cache différent')
        rows=[];report={'status':'running','runs':rows,'seconds_per_arm':a.seconds,'cycles':a.cycles,'unprofiled':True,'promotion_not_decided':True}
        def cap():
            cloned=(cache/'engines',cache/'modeles')
            size=sum(p.stat().st_size for p in out.rglob('*') if p.is_file() and not p.is_symlink() and not any(p.is_relative_to(q) for q in cloned))
            need(size<=32*1024**2,'budget logs/profil hors plans clonés dépassé');return size
        try:
            for i,arm in enumerate(bench.ORDER[:4*a.cycles],1):
                stage=stages[arm];need(sha(stage/bench.MODULE)==pre['stages'][arm]['module_sha256'],'module changé avant bras')
                base=out/f'{i:02d}-{arm}';data=out/f'settings-{base.name}';data.mkdir()
                shutil.copyfile(original/'shaders.cache',cache/'shaders.cache');need(sha(cache/'shaders.cache')==pre['shader_seed_sha256'],'shader seed changé')
                shutil.copyfile(bench.SEED/'settings-warm/settings.toml',data/'settings.toml')
                (data/'play.toml').write_text(re.sub(r'^install_dir = .*$',f'install_dir = "{data / "moteurs"}"',settings,flags=re.M))
                cmd=bench.reader_argv(pre['recipe'],stage,data,base,a.seconds);env=dict(env0,LD_LIBRARY_PATH=str(stage))
                bench.run_process(cmd,base,env,a.seconds,trace=False)
                need(bench.cache_snapshot(cache)==state,'cache plan/poids modifié')
                need(sha(stage/bench.MODULE)==pre['stages'][arm]['module_sha256'],'module changé après bras')
                row=dict(arm=arm,tag=base.name,thermal=bench.thermal_record(base.with_suffix('.thermal.csv')),
                         **bench.assess(base,pre['plans'],warm,a.seconds))
                row['window_ms'].update(parse_p99(base.with_suffix('.log').read_text(),row['window_ms']['n']))
                rows.append(row);bench.save(base.with_suffix('.result.json'),row);report['proof_bytes_excluding_cloned_plans']=cap();bench.save(out/'report.json',report)
                print(base.name,'p50/p95/p99',row['window_ms'],flush=True)
                if i%4==0:
                    r=summarize_p99(rows[-4:])[0];need(r['comparable'],'cycle non comparable; conserver sans reroll')
            rounds=summarize_p99(rows);gates=[gate(r) for r in rounds]
            report.update({'status':'complete','rounds':rounds,'prospective_gates':gates,
                           'candidate_screen_passed':len(rounds)==2 and all(x['passed'] for x in gates),
                           'short_diagnostic_only':a.seconds<45,'promotion_not_decided':True});bench.save(out/'report.json',report)
            print('ABBA / BAAB terminal, screen',report['candidate_screen_passed'],flush=True)
        except BaseException as exc:
            report.update({'status':'failed','error':str(exc)});bench.save(out/'report.json',report);raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',type=Path)
    p.add_argument('--seconds',type=int,choices=(8,15,45),default=15);p.add_argument('--cycles',type=int,choices=(1,2),default=2)
    p.add_argument('--preflight-receipt',type=Path);a=p.parse_args();need(bool(a.out)==a.local_authorized,'doit réserver avant sortie GPU')
    pre,*args=preflight();print('CPU exact preflight PASS; p99 ms; no GPU started',flush=True)
    if a.preflight_receipt:
        need(a.preflight_receipt.parent.resolve()==HERE and not a.preflight_receipt.exists(),'reçu préflight neuf');bench.save(a.preflight_receipt,pre)
    if a.local_authorized:measure(pre,*args,a)


if __name__=='__main__':main()
