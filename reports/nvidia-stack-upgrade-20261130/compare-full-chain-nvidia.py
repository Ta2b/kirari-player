#!/usr/bin/env python3
"""Warm RC11 NVIDIA full chain on the same six-second SNK window as portable AB."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130'
BASE=UP/'combined-11.5'
OUT=UP/'full-chain-common-nvidia-v2'
PRE=HERE/'full-chain-common-nvidia-preflight-v2.json'
REPORT=HERE/'full-chain-common-nvidia-result-v2.json'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,data):Path(path).write_text(json.dumps(data,indent=2)+'\n')
def require(ok,why):
    if not ok:raise RuntimeError(why)
def inventory(profile):
    engine=profile/'.cache/kirari/engines'
    return {str(p.relative_to(engine)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(engine.rglob('*')) if p.is_file() and (p.suffix=='.engine' or p.name.endswith('.engine.sha256') or p.name.endswith('.engine.json'))}


def prepare():
    require(not OUT.exists() and not PRE.exists(),'fresh private profile')
    # CPU-only preparation is COW metadata, with a stricter reserve before GPU.
    require(shutil.disk_usage(UP).free>2*1024**3,'disk margin CPU')
    old=read(BASE/'warm.command.json');argv=old['argv'];proof=read(BASE/'warm.result.json')
    require(proof['cache_only'] and proof['grade']==False and proof['reading']['engine']=='tensorrt','exact warm baseline')
    OUT.mkdir();subprocess.run(['cp','-a','--reflink=always',str(BASE/'profil'),str(OUT/'profil')],check=True)
    settings=OUT/'settings';settings.mkdir();raw=(BASE/'settings-warm/play.toml').read_text();require('enabled = false' in raw and 'temporal_fix = "light"' in raw,'grade and temporal settings')
    old_install=str(BASE/'settings-warm/moteurs');require(raw.count(old_install)==1,'one install path')
    (settings/'play.toml').write_text(raw.replace(old_install,str(settings/'moteurs')))
    # V1 was stopped before the first frame: its settings.toml engine preference
    # had not been copied, so it selected Vulkan. Keep the red receipt and use
    # the exact previously qualified NVIDIA preference for the distinct V2.
    engine_settings=BASE/'settings-warm/settings.toml';shutil.copy2(engine_settings,settings/'settings.toml')
    with (settings/'settings.toml').open('rb') as f:preferred=tomllib.load(f)['engines']['preferred']
    require(preferred['upscale']=='tensorrt' and preferred['interpolate']=='tensorrt','NVIDIA engine preference')
    out=[]
    for arg in argv:
        if arg.startswith('--seconds='):arg='--seconds=6'
        elif arg.startswith('--rife='):arg='--rife=2'
        elif arg.startswith('--data-dir='):arg=f'--data-dir={settings}'
        elif arg.startswith('--stats='):arg=f'--stats={OUT}/reader.tsv'
        elif arg.startswith('--bench-out='):arg=f'--bench-out={OUT}/reader.toml'
        out.append(arg)
    out.append('--no-shot-cuts')
    before=inventory(BASE/'profil');cloned=inventory(OUT/'profil');require(before and before==cloned,'exact warm cache clone')
    exact_stage=Path(argv[0]).parent.parent
    subprocess.run([sys.executable,'-B',str(HERE/'stage-cert-exact.py'),'--verify',str(exact_stage)],check=True)
    write(PRE,{'scope':'RC11 NVIDIA actual reader SPAN native C64 + RIFE425 x2 + TFix Light half, grade off, SNK 220–226s, same portable settings, diagnostic measured work not necessarily equal frames',
        'gpu':False,'argv':out,'source_sha256':sha(argv[2]),'settings_sha256':sha(settings/'play.toml'),'engine_settings_sha256':sha(settings/'settings.toml'),'stage_bin_sha256':sha(argv[0]),'base_cache':before,'private_cache':cloned,
        'previous_v1_failure_sha256':sha(HERE/'full-chain-common-nvidia-result-v1.json')})
    print('CPU full-chain NVIDIA preflight PASS',len(cloned),'cache records')


def run():
    p=read(PRE);argv=p['argv'];require(not REPORT.exists() and not (OUT/'reader.log').exists(),'no reroll')
    require(shutil.disk_usage(UP).free>3*1024**3,'disk margin GPU')
    require(sha(argv[2])==p['source_sha256'] and sha(argv[0])==p['stage_bin_sha256'] and sha(OUT/'settings/play.toml')==p['settings_sha256'] and sha(OUT/'settings/settings.toml')==p['engine_settings_sha256'],'source/settings/stage identity')
    require(inventory(OUT/'profil')==p['private_cache'] and inventory(BASE/'profil')==p['base_cache'],'cache before')
    env=os.environ.copy();profile=OUT/'profil';env.update(XDG_DATA_HOME=str(profile/'.local/share'),XDG_CONFIG_HOME=str(profile/'.config'),XDG_CACHE_HOME=str(profile/'.cache'),XDG_STATE_HOME=str(profile/'.local/state'),TMPDIR=str(profile/'tmp'),LD_LIBRARY_PATH=str(Path(argv[0]).parent),SDL_VIDEODRIVER='wayland',KIRARI_AB_RIFE_D1_CRD='0')
    env.pop('LD_PRELOAD',None)
    telemetry=['nvidia-smi','--query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used','--format=csv']
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ('kirari','trtexec','nvcc','nsys','ncu'):require(subprocess.run(['pgrep','-x',name],stdout=subprocess.DEVNULL).returncode==1,'concurrent '+name)
        with (OUT/'before.csv').open('x') as out:subprocess.run(telemetry,stdout=out,check=True,timeout=10)
        with (OUT/'reader.log').open('x') as out:rc=subprocess.run(argv,env=env,stdout=out,stderr=subprocess.STDOUT,timeout=90).returncode
        with (OUT/'after.csv').open('x') as out:subprocess.run(telemetry,stdout=out,check=True,timeout=10)
    log=(OUT/'reader.log').read_text(errors='replace');result={'scope':p['scope'],'exit':rc,'cache_unchanged':inventory(OUT/'profil')==p['private_cache'],'base_unchanged':inventory(BASE/'profil')==p['base_cache'],'log_sha256':sha(OUT/'reader.log')}
    if (OUT/'reader.toml').exists():
        with (OUT/'reader.toml').open('rb') as f:data=tomllib.load(f)
        result['metrics']=data;result['stage_sum_ms']=sum(s['total_ms'] for s in data.get('gpu_stage',[]))
        result['chain_only_sum_ms']=sum(s['total_ms'] for s in data.get('gpu_stage',[]) if any(n in s['name'] for n in ('TemporalFix','moteur SPAN','moteur RIFE')))
        result['chain_gpu_per_fresh_ms']=result['chain_only_sum_ms']/max(1,data.get('new_frames',0))
    result['route_pass']=rc==0 and 'TensorRT 110500 sur NVIDIA GeForce RTX 4070 Ti' in log and 'stabilisation temporelle light fusionnée' in log and 'réseau à demi-taille' in log and 'moteur SPAN FP16 natif' in str(result.get('metrics',{})) and 'moteur RIFE fusionné' in str(result.get('metrics',{})) and not re.search(r'DeviceLost|lecture sans elle|RIFE à la place|construction de aji-v3-',log,re.I)
    write(REPORT,result);print('NVIDIA full chain',result.get('route_pass'),result.get('stage_sum_ms'),result.get('chain_only_sum_ms'),result.get('metrics',{}).get('new_frames'))
    require(result['route_pass'] and result['cache_unchanged'] and result['base_unchanged'],'route/cache guard')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--prepare',action='store_true');a.add_argument('--local-authorized',action='store_true');v=a.parse_args();require(v.prepare!=v.local_authorized,'one phase');prepare() if v.prepare else run()
