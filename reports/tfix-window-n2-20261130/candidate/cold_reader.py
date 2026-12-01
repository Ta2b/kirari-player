"""Froid local de la seule tête N2, puis vraie fenêtre et lecture (RTX allouée explicitement)."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

job=Path(__file__).resolve().parent
root=job.parents[2]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
old=up/'combined-11.5'
baseline=old/'profil/.cache/kirari'
uuid='GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31'
driver='620.70.06'
fixture_dir=Path('/tmp/kirari-tfix-window-n2.lA0mNq/fixtures')
py=sys.executable

def require(ok,why):
    if not ok:raise RuntimeError(why)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,obj):Path(p).write_text(json.dumps(obj,indent=2)+'\n')
def plans(p):return {x.name:sha(x) for x in Path(p).glob('*.engine')}
def check_preconditions():
    receipt=json.loads((job/'relink/manifest.json').read_text());command=json.loads((old/'warm.command.json').read_text())
    for arm in 'AB':
        d=receipt['arms'][arm];stage=Path(d['stage'])
        require(sha(stage/'kirari')==d['kirari_sha256'] and sha(stage/'kirari_backend_tensorrt.so')==d['backend_sha256'],'stage altéré')
    expected=command['cache_before'];require(len(expected)==11 and plans(baseline/'engines')==expected,'cache RC115 stock inattendu')
    require(sha(command['argv'][2])==json.loads((old/'fixture.json').read_text())['sha256'],'vidéo source différente')
    fix=json.loads((job.parent/'fixture-manifest.json').read_text());require(sha(fixture_dir/'manifest.json')==sha(job.parent/'fixture-manifest.json'),'fixture différente')
    for w in fix['windows']:
        for name,file in w['files'].items():require(sha(fixture_dir/name)==file['sha256'],'fixture altérée')
    return receipt,command

def prepare_profile(work,arm,command):
    p=work/arm; p.mkdir();cache=p/'cache/kirari'; e=cache/'engines';e.mkdir(parents=True)
    for name,digest in command['cache_before'].items():
        src=baseline/'engines'/name; r=Path(str(src)+'.sha256')
        require(sha(src)==digest and r.read_text().split()[0]==digest,'plan et reçu différents')
        shutil.copy2(src,e/name);shutil.copy2(r,e/r.name)
    for v in (baseline/'engines').glob('rife-natif-*.verdict'):shutil.copy2(v,e/v.name)
    shutil.copytree(baseline/'modeles',cache/'modeles')
    shader=baseline/'shaders.cache'
    if shader.is_file():shutil.copy2(shader,cache/shader.name)
    for d in ('tmp','data','config','state','cuda-cache','gl-cache'):(p/d).mkdir()
    settings=p/'settings';settings.mkdir()
    for name in ('settings.toml','play.toml'):
        shutil.copy2(old/'settings-warm'/name,settings/name)
    play=settings/'play.toml'
    text,n=re.subn(r'^install_dir = .+$',f'install_dir = {json.dumps(str(settings/"moteurs"))}',play.read_text(),flags=re.M)
    require(n==1,'config moteurs non isolée');play.write_text(text)
    require(plans(e)==command['cache_before'],'copie de plans différente')
    return p

def environment(profile,stage,out):
    env={**os.environ,'XDG_CACHE_HOME':str(profile/'cache'),'XDG_DATA_HOME':str(profile/'data'),
         'XDG_CONFIG_HOME':str(profile/'config'),'XDG_STATE_HOME':str(profile/'state'),
         'TMPDIR':str(profile/'tmp'),'TMP':str(profile/'tmp'),'TEMP':str(profile/'tmp'),
         'CUDA_CACHE_PATH':str(profile/'cuda-cache'),'__GL_SHADER_DISK_CACHE_PATH':str(profile/'gl-cache'),
         'CUDA_VISIBLE_DEVICES':uuid,'LD_LIBRARY_PATH':str(stage)+':/opt/cuda/lib64',
         'LD_DEBUG':'libs','LD_DEBUG_OUTPUT':str(out/'loader'),'SDL_VIDEODRIVER':'wayland','KIRARI_AB_RIFE_D1_CRD':'0'}
    env.pop('LD_PRELOAD',None)
    return env

def snapshot(out):
    text=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=uuid,name,driver_version,temperature.gpu,power.draw,utilization.gpu,memory.used','--format=csv'],text=True)
    out.write_text(text);require(driver in text and uuid in text,'RTX/pilote inattendus')

def cold(out,receipt,command):
    work=Path(tempfile.mkdtemp(prefix='kirari-tfix-n2-reader.',dir='/dev/shm'))
    require(shutil.disk_usage(work).free>512*2**20,'RAM scratch insuffisant')
    dump(out/'scratch.json',{'work':str(work)})
    for arm in 'AB':prepare_profile(work,arm,command)
    profile=work/'B';stage=Path(receipt['arms']['B']['stage']);engine_dir=profile/'cache/kirari/engines'
    argv=list(command['argv']);argv[0]=str(stage/'kirari');argv.remove('--trt-cache-only')
    for i,t in enumerate(argv):
        if t.startswith('--seconds='):argv[i]='--seconds=6'
        elif t.startswith('--data-dir='):argv[i]=f'--data-dir={profile/"settings"}'
        elif t.startswith('--stats='):argv[i]=f'--stats={out/"player.tsv"}'
        elif t.startswith('--bench-out='):argv[i]=f'--bench-out={out/"player.toml"}'
    dump(out/'command.json',{'argv':argv,'before':plans(engine_dir),'stage':str(stage),'profile':str(profile)})
    for name in ('kirari','trtexec','nvcc','nsys','ncu'):
        require(subprocess.run(['pgrep','-x',name],stdout=subprocess.DEVNULL).returncode==1,'processus concurrent '+name)
    snapshot(out/'gpu-before.csv')
    env=environment(profile,stage,out)
    with (out/'player.log').open('x') as f:
        proc=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=160)
    (out/'player.exit').write_text(f'{proc.returncode}\n')
    after=plans(engine_dir);before=command['cache_before'];new=set(after)-set(before)
    dump(out/'after-plans.json',after)
    # Archiver un nouveau plan/métadonnées même si la garde lecteur ultérieure refuse.
    for n in new:
        for suffix in ('','.sha256','.build.log','.layers.json'):
            p=engine_dir/(n+suffix)
            if p.is_file():shutil.copy2(p,out/p.name)
    require(proc.returncode==0,'lecture exit non nul')
    require(len(new)==1 and all(after.get(n)==h for n,h in before.items()),'nouveau build non isolé N2')
    name=next(iter(new));new_plan=engine_dir/name;build_log=(engine_dir/(name+'.build.log')).read_text()
    require('tfix-s1-conf-n2-v1-' in build_log and '--builderOptimizationLevel=5' in build_log and
            '--tilingOptimizationLevel=3' in build_log and '--inputIOFormats=chw' in build_log and '--outputIOFormats=chw' in build_log,'recette N2 différente')
    log=(out/'player.log').read_text(errors='replace');require('N2 série retenue' in log,'garde locale N2 n’a pas retenu la tête')
    require('stabilisation temporelle light fusionnée' in log and 'RIFE fusionné chargé' in log and not re.search(r'DeviceLost|lecture sans elle|Vulkan à la place',log,re.I),'lecteur incomplet')
    mods=[ln.split('calling init:',1)[1].strip() for p in out.glob('loader.*') for ln in p.read_text(errors='replace').splitlines()
          if 'calling init:' in ln and ln.rstrip().endswith('/kirari_backend_tensorrt.so')]
    require(mods and set(mods)=={str(stage/'kirari_backend_tensorrt.so')},'module candidat non attesté')
    d=tomllib.loads((out/'player.toml').read_text());require(d['engine']=='tensorrt' and d['work_height']==1080 and d['new_frames']>0,'aucune lecture réelle')
    sys.path.insert(0,str(root/'tools/bench'))
    from nvidia_ablation_e2e import presentation_evidence
    pres=presentation_evidence(str(out/'player'));require(not pres['validation'] and pres['feedback']>0,'présentation non confirmée')
    # Parité indépendante de la sérialisation bâtie à froid sur deux fenêtres réelles, N6 stock encore épinglé.
    prefixes=('87a1f','c73f','1e35c','d9b83','bcaf')
    common=[str(next(engine_dir.glob(f'aji-v3-{p}*.engine'))) for p in prefixes]
    wargv=[str(job.parent/'window'),*common,str(new_plan),str(fixture_dir),str(out/'window-raw')]
    wenv={**os.environ,'CUDA_VISIBLE_DEVICES':uuid,'LD_LIBRARY_PATH':str(stage)+':/opt/cuda/lib64'}
    with (out/'window.log').open('x') as f:subprocess.run(wargv,env=wenv,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=50)
    with (out/'window-oracle.json').open('x') as f:subprocess.run([py,'-B',str(job.parent/'fixtures.py'),str(fixture_dir),'--verify',str(out/'window-raw')],env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'},stdout=f,check=True)
    dump(out/'result.json',{'new_plan':name,'sha256':after[name],'stock_plans_unchanged':True,'cold_local':True,
                           'native_N2_selected':True,'independent_window_exact':True,'new_frames':d['new_frames'],
                           'dropped':d['dropped'],'missing':d['missing'],'presentation':pres,'scope':'functional only; bureau actif'})
    snapshot(out/'gpu-after.csv')
    print((out/'result.json').read_text(),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--local-authorized',action='store_true');parser.add_argument('--out',type=Path)
    args=parser.parse_args();receipt,command=check_preconditions()
    if not args.local_authorized:
        print('CPU PASS : stages A/B, vidéo, 11 plans stock/reçus et fixtures ; aucun GPU');sys.exit(0)
    require(args.out is not None and args.out.resolve().parent==job,'sortie nouvelle du chantier')
    out=args.out.resolve();require(not out.exists(),'sortie existe')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(root/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();cold(out,receipt,command)
