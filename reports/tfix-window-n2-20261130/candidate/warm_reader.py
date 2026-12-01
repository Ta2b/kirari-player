"""Lecture A/B cache seul ABBA et BAAB sous bureau actif ; aucune construction ou promotion."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time
import tomllib

from cold_reader import (job,root,old,uuid,driver,sha,dump,plans,require,environment,snapshot,check_preconditions)

def monitor_cmd(fields,kind):
    return ['nvidia-smi','-i',uuid,'--query-'+kind+'='+','.join(fields),'--format=csv','--loop-ms=250']

def pids(profile,arm):
    return profile/'cache/kirari/engines'

def one(out,profile,stage,command,expected,arm,seconds):
    out.mkdir();settings=profile/(out.name+'-settings');settings.mkdir()
    for n in ('settings.toml','play.toml'):shutil.copy2(old/'settings-warm'/n,settings/n)
    play=settings/'play.toml';s,n=re.subn(r'^install_dir = .+$',f'install_dir = {json.dumps(str(settings/"moteurs"))}',play.read_text(),flags=re.M)
    require(n==1,'settings non isolés');play.write_text(s)
    argv=list(command['argv']);argv[0]=str(stage/'kirari')
    for i,t in enumerate(argv):
        if t.startswith('--seconds='):argv[i]=f'--seconds={seconds}'
        elif t.startswith('--data-dir='):argv[i]=f'--data-dir={settings}'
        elif t.startswith('--stats='):argv[i]=f'--stats={out/"player.tsv"}'
        elif t.startswith('--bench-out='):argv[i]=f'--bench-out={out/"player.toml"}'
    require('--trt-cache-only' in argv and plans(pids(profile,arm))==expected,'cache-only ou plans différents')
    dump(out/'command.json',{'arm':arm,'argv':argv,'plans':expected,'module_sha256':sha(stage/'kirari_backend_tensorrt.so')})
    snapshot(out/'gpu-before.csv')
    env=environment(profile,stage,out);env.pop('LD_DEBUG',None);env.pop('LD_DEBUG_OUTPUT',None)
    fields=['timestamp','uuid','temperature.gpu','power.draw','utilization.gpu','utilization.memory','memory.used','pstate','clocks.sm','clocks.mem','display_active']
    cfields=['gpu_uuid','pid','process_name','used_gpu_memory']
    maps=[]
    with (out/'gpu-during.csv').open('w') as g,(out/'compute-during.csv').open('w') as c,(out/'player.log').open('w') as f:
        monitors=[subprocess.Popen(monitor_cmd(fields,'gpu'),stdout=g,stderr=g),subprocess.Popen(monitor_cmd(cfields,'compute-apps'),stdout=c,stderr=c)]
        proc=subprocess.Popen(argv,env=env,stdout=f,stderr=subprocess.STDOUT)
        start=time.monotonic()
        try:
            while proc.poll() is None and time.monotonic()-start<20 and not maps:
                try:maps=[line for line in Path(f'/proc/{proc.pid}/maps').read_text().splitlines() if line.endswith('/kirari_backend_tensorrt.so')]
                except FileNotFoundError:break
                if not maps:time.sleep(.1)
            proc.wait(timeout=max(1,50-(time.monotonic()-start)))
        finally:
            if proc.poll() is None:proc.kill();proc.wait(timeout=5)
            for m in monitors:
                m.terminate()
                try:m.wait(timeout=2)
                except subprocess.TimeoutExpired:m.kill();m.wait(timeout=2)
    snapshot(out/'gpu-after.csv')
    (out/'loader-maps.txt').write_text('\n'.join(maps)+'\n')
    require(maps and all(x.endswith(str(stage/'kirari_backend_tensorrt.so')) for x in maps),'module chargé non attesté')
    require(proc.returncode==0 and plans(pids(profile,arm))==expected,'lecture/cache-only échoué')
    log=(out/'player.log').read_text(errors='replace')
    require('plans en cache uniquement, constructeur désactivé' in log and 'construction de aji-v3-' not in log,'construction inattendue')
    require(('N2 série retenue' in log)==(arm=='B') and 'stabilisation temporelle light fusionnée' in log and
            'RIFE fusionné chargé' in log and not re.search(r'DeviceLost|lecture sans elle|Vulkan à la place',log,re.I),'route différente ou garde N2 rejetée')
    d=tomllib.loads((out/'player.toml').read_text());require(d['engine']=='tensorrt' and d['work_height']==1080 and d['new_frames']>0,'lecture vide')
    import sys
    sys.path.insert(0,str(root/'tools/bench'))
    from nvidia_ablation_e2e import presentation_evidence
    pres=presentation_evidence(str(out/'player'));require(not pres['validation'] and pres['feedback']>0,'présentation invalide')
    tf=[x for x in d['gpu_stage'] if x['name']=='TemporalFix fusionné fenêtre 1920×1080'];require(len(tf)==1 and tf[0]['count']>0,'étage TFix absent')
    variants=re.findall(r'SPAN FP16 : (.+?) retenu,',log)
    # Pic NVML du processus (pas le total bureau), sur les points effectivement échantillonnés.
    mem=[]
    with (out/'compute-during.csv').open() as f:
        for r in csv.DictReader(f,skipinitialspace=True):
            if r.get('pid')==str(proc.pid):
                values=r.get('used_gpu_memory [MiB]','').split()
                if values and values[0].isdigit():mem.append(int(values[0]))
    require(mem,'télémétrie VRAM processus absente')
    def util(name):
        with (out/name).open() as f:
            row=next(csv.DictReader(f,skipinitialspace=True))
            return float(row['utilization.gpu [%]'].split()[0])
    pres.pop('confirmed_pts',None)
    result={'arm':arm,'tf_gpu_ms':tf[0],'visible':pres,'new_frames':d['new_frames'],'dropped':d['dropped'],'missing':d['missing'],
            'span_variant':d.get('span_variant'),'span_algorithm':variants,'rife_native_restored':'RIFE natif repris du verdict gardé' in log,
            'vram_mib_peak_sampled':max(mem),'vram_mib_median_sampled':statistics.median(mem),
            'vram_mib_playback_tail_median_approx':statistics.median(mem[-min(len(mem),max(1,4*(seconds-1))):]),
            'vram_sample_count':len(mem),'gpu_pre_util_pct':util('gpu-before.csv'),'gpu_post_util_pct':util('gpu-after.csv')}
    dump(out/'result.json',result)
    print(out.name,arm,'TFix',tf[0]['median_ms'],tf[0]['p95_ms'],'visible',pres['feedback'],'drops',d['dropped'],'VRAM peak',max(mem),flush=True)
    return result

def summarize(runs):
    rows=[]
    for i,order in enumerate(('ABBA','BAAB')):
        group=runs[i*4:i*4+4];require(''.join(r['arm'] for r in group)==order,'ordre')
        def arms(key):return [statistics.median(key(r) for r in group if r['arm']==arm) for arm in 'AB']
        med,p95=arms(lambda r:r['tf_gpu_ms']['median_ms']),arms(lambda r:r['tf_gpu_ms']['p95_ms'])
        visible=arms(lambda r:r['visible']['visible_fps']);missing=arms(lambda r:r['missing']);p99=arms(lambda r:r['visible']['visible_p99_ms'])
        p50_gain=100*(1-med[1]/med[0]);p95_gain=100*(1-p95[1]/p95[0])
        variants={(tuple(r['span_algorithm']),r['span_variant'],r['rife_native_restored']) for r in group}
        variant_ok=len(variants)==1 and all(r['span_algorithm'] and r['rife_native_restored'] for r in group)
        background_pre=[r['gpu_pre_util_pct'] for r in group];background_post=[r['gpu_post_util_pct'] for r in group]
        rows.append({'order':order,'tf_med_ms_AB':med,'tf_p95_ms_AB':p95,'tf_med_gain_pct':p50_gain,'tf_p95_gain_pct':p95_gain,
                     'visible_fps_AB':visible,'visible_p99_ms_AB':p99,'missing_AB':missing,'same_logged_variants':variant_ok,
                     'background_pre_range_pp':max(background_pre)-min(background_pre),'background_post_range_pp':max(background_post)-min(background_post),
                     'diagnostic_stage_gate':p50_gain>=5 and p95_gain>=5 and variant_ok,
                     'diagnostic_reader_no_degradation':visible[1]>=visible[0]*.98 and missing[1]<=missing[0] and p99[1]<=p99[0]})
    return {'scope':'bureau actif, lecteur 1080p→4K SDR, TFix Light RIFE7 SPAN native, mêmes plans sauf tête N2 ; pas plafond repos',
            'complete':True,'runs':runs,'passes':rows,'stage_p99_available':False,
            'desktop_stage_candidate':all(x['diagnostic_stage_gate'] for x in rows),
            'desktop_reader_candidate':all(x['diagnostic_stage_gate'] and x['diagnostic_reader_no_degradation'] for x in rows),
            'qualified_for_production':False,'warning':'Médiane de deux médianes de run par bras/passage, non quantile regroupé ; GPU actif et VRAM échantillonnée.'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',type=Path)
    a=p.parse_args();cold=job/'gpu-cold-20261130';r=json.loads((cold/'result.json').read_text());receipt,command=check_preconditions()
    require(r['cold_local'] and r['native_N2_selected'] and r['independent_window_exact'],'preuve froide absente')
    if not a.local_authorized:
        print('CPU PASS: warm A/B, 2x3 s warmups, 8x6 s ABBA/BAAB, aucune exécution GPU');raise SystemExit(0)
    out=a.out.resolve();require(out.parent==job and not out.exists(),'sortie neuve')
    work=Path(json.loads((cold/'scratch.json').read_text())['work']);require(work.parent==Path('/dev/shm') and work.name.startswith('kirari-tfix-n2-reader.'),'scratch inattendu')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a1,(root/'build/chantier-nvidia/rtx.lock').open('rb') as a2:
        for lock in (a1,a2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();expected={'A':command['cache_before'],'B':json.loads((cold/'after-plans.json').read_text())}
        for arm in 'AB':require(plans(pids(work/arm,arm))==expected[arm],'cache warm différent')
        for name in ('kirari','trtexec','nvcc','nsys','ncu'):
            require(subprocess.run(['pgrep','-x',name],stdout=subprocess.DEVNULL).returncode==1,'processus concurrent '+name)
        for arm in 'AB':one(out/f'warmup-{arm}',work/arm,Path(receipt['arms'][arm]['stage']),command,expected[arm],arm,3)
        measured=[]
        for i,arm in enumerate('ABBABAAB'):
            measured.append(one(out/f'{i:02}-{arm}',work/arm,Path(receipt['arms'][arm]['stage']),command,expected[arm],arm,6))
        summary=summarize(measured);dump(out/'summary.json',summary)
        print('PASS',len(measured),'runs; stage candidate',summary['desktop_stage_candidate'],'reader candidate',summary['desktop_reader_candidate'],flush=True)
