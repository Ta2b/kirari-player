"""Vrai lecteur privé Vulkan sans SPAN : disabled, froid tuned, injection chaude et reprise. Pas de GPU au prévol."""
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
import tempfile
import tomllib

job=Path(__file__).resolve().parent;root=job.parents[4]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130';stage=up/'cert-exact-stage/stage'
sys.path.insert(0,str(root/'tools/bench/zml'))
from lecture import configuration,player_environment,run as player_run
sys.path.insert(0,str(job.parent/'window-vulkan'))
from qualify import snapshot

SOURCE=Path('/home/ta2b/Downloads/[MTBB] Shingeki no Kyojin S1 (BD 1080p)/[MTBB] Shingeki no Kyojin - 01v2 (BD 1080p) [0FE64CCD].mkv')
MODEL=stage/'models/temporalfix/temporalfix_s1_v1.1_op18_fp16.onnx'
MODEL_SHA='90deed0d4b672c918e112a760107455a9a1689db22b5b45311b23953ab3dd35f'
PATCH_SHA='608a38e88d9d47edb85a4794084a70cddda3cc4364dc8864e8fe20eca94f3d07'
MARK='TFIX_VK_PRIVATE_INJECTION: fenêtre réelle soumise, SPAN absent'
REOPEN='TemporalFix Vulkan privé refusé en lecture (refus de banc après enqueue TFix Vulkan) : réouverture sans lui'
SKIP='TemporalFix Vulkan privé refusé plus tôt en lecture : lecture sans lui, SPAN inchangé'

def check(ok,why):
    if not ok: raise RuntimeError(why)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,obj):
    with p.open('x') as f:json.dump(obj,f,indent=2,ensure_ascii=False);f.write('\n')

def preflight():
    rec=json.loads((job/'relink-receipt.json').read_text())
    check(rec['reviewed_patch_sha256']==PATCH_SHA and not rec['gpu'],'patch/données CPU')
    check(rec['boundary']['stock']==rec['boundary']['private'] and rec['boundary']['stock']['abi']==66,'ABI')
    check(len(rec['shaders'])==8 and rec['embedded_check'].startswith('CPU PASS'),'shaders')
    check(rec['diagnostic_reader']['distinct_test_only'] and not rec['diagnostic_reader']['gpu'],'diagnostic non isolé')
    for item in list(rec['outputs'].values())+[rec['diagnostic_reader']]:check(sha(item['path'])==item['sha256'],'binaire/artefact relink modifié')
    check(MODEL.is_file() and sha(MODEL)==MODEL_SHA and SOURCE.is_file(),'source ou modèle absent')
    for program in (rec['outputs']['kirari']['path'],rec['diagnostic_reader']['path']):
        result=subprocess.run([program,'--version'],capture_output=True,text=True,timeout=15,check=True)
        check('kirari' in result.stdout.lower(),'version non attestée')
    return rec

def stage_binary(parent,program,module):
    parent.mkdir()
    shutil.copyfile(program,parent/'kirari');(parent/'kirari').chmod(0o700)
    shutil.copyfile(module,parent/'kirari_backend_vulkan.so')
    for name in ('models','luts'):(parent/name).symlink_to(stage/name,target_is_directory=True)
    check(sha(parent/'kirari')==sha(program) and sha(parent/'kirari_backend_vulkan.so')==sha(module),'copie binaires')
    return parent/'kirari'

def plans(cache):
    return {str(p.relative_to(cache)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in cache.rglob('*.ajpvk')}

def graphics_preflight(out):
    # Ce banc est fonctionnel, pas une mesure de débit; bureau autorisé par réservation, compute concurrent refusé.
    pmon=subprocess.check_output(['nvidia-smi','pmon','-s','u','-d','1','-c','3'],text=True,timeout=6)
    whitelist={'kwin_wayland','plasmashell','polkit-kde-auth','Xwayland','Code','Codex'}
    for line in pmon.splitlines():
        fields=line.split()
        if not fields or fields[0].startswith('#'):continue
        check(len(fields)>=10 and fields[2] in ('G','C+G') and fields[9] in whitelist,'charge non graphique concurrente')
        check(fields[5] in ('0','-') and fields[6] in ('0','-'),'encode/décode concurrent')
    (out/'pmon-before.txt').write_text(pmon)
    for proc in ('kirari','trtexec','nvcc','private_window'):
        check(subprocess.run(['pgrep','-x',proc],stdout=subprocess.DEVNULL).returncode==1,f'processus {proc} concurrent')

def config(path):
    configuration(path,'vulkan');p=path/'play.toml'
    content=p.read_text().replace('upscale = true','upscale = false').replace('span_precision = "balanced"','span_precision = "balanced"\ntemporal_fix = "light"\ntemporal_fix_full = false')
    content+='\n[updates]\nmode = "never"\n';p.write_text(content)
    t=tomllib.loads(content)
    check(not t['image']['upscale'] and t['image']['temporal_fix']=='light' and not t['image']['temporal_fix_full'] and
          not t['grade']['enabled'] and t['interpolation']['factor']==0,'réglage no-SPAN/grade/TFix')

def phase(out,ram,env,phase_name,program,private,inject):
    settings=ram/('settings-'+phase_name);config(settings)
    runenv=dict(env)
    for key in list(runenv):
        if key.startswith('KIRARI_AB_') or key in ('LD_PRELOAD','LD_AUDIT'):runenv.pop(key,None)
    if private:runenv['KIRARI_AB_TFIX_VK_PRIVATE']='1'
    if inject:runenv['KIRARI_AB_TFIX_VK_INJECT']='1'
    runenv.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    stats=out/(phase_name+'.tsv');log=out/(phase_name+'.log')
    argv=[str(program),'play',str(SOURCE),'--debug','--mute','--no-resume','--present=wayland','--window=1280x720',
          '--seconds=5','--start=220.0','--work-height=1080','--no-upscale','--rife=0','--no-scene-map',
          '--no-span-reuse','--no-span-tiles','--sdr',f'--data-dir={settings}',f'--stats={stats}']
    check(not any(arg.startswith('--bench-out') for arg in argv),'bench-out interdit, désactive le repli')
    dump(out/(phase_name+'.command.json'),{'argv':argv,'private':private,'inject':inject,'bench_out':False})
    (out/(phase_name+'.play.toml')).write_text((settings/'play.toml').read_text())
    player_run(argv,log,480 if phase_name=='cold' else 180,runenv)
    text=log.read_text(errors='replace')
    with stats.open(newline='') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    fresh=sum(row.get('fresh')=='1' for row in rows)
    check(fresh>0,'aucune image fraîche après lecture')
    check('backend Vulkan' in text and 'profil GPU · grade HDR' not in text and
          'SPAN refusé après la préparation' not in text,'route/grade/repli SPAN inattendu')
    loaded='stabilisation temporelle light fusionnée' in text
    if phase_name=='disabled':check(not loaded and 'TensorRT seulement' in text and MARK not in text,'opt-in non fermé')
    elif phase_name=='cold':check(loaded and 'stabilisation temporelle : ' in text and MARK not in text,'TFix froid non chargé')
    else:
        check(loaded and text.count(MARK)==1 and REOPEN in text and SKIP in text,'refus/repli attendu absent')
        starts=[text.index(s) for s in ('stabilisation temporelle light fusionnée',MARK,REOPEN,SKIP)]
        check(starts==sorted(starts),'ordre de reprise inattendu')
        after=text[starts[-1]:]
        check(re.search(r'présentation : niveau .*? [1-9][0-9]* présentées',after) is not None,
              'aucune présentation attestée après le saut TFix')
        check('stabilisation temporelle light fusionnée' not in after,'TFix rechargé après son refus')
    return {'fresh':fresh,'loaded':loaded,'injected':text.count(MARK),'reopened_without_tfix':SKIP in text,
            'constructed':'construit en ' in text}

def gpu(out,rec):
    check(out.parent==job and not out.exists(),'nouvelle sortie locale attendue')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(root/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();graphics_preflight(out);snapshot(out/'gpu-before.csv')
        check(shutil.disk_usage('/dev/shm').free>2*1024**3,'RAM privée insuffisante')
        ram=Path(tempfile.mkdtemp(dir='/dev/shm',prefix='kirari-tfix-vk-reader.'))
        env=player_environment(ram);cache=Path(env['XDG_CACHE_HOME'])/'kirari/engines'
        module=Path(rec['outputs']['kirari_backend_vulkan.so']['path'])
        stock=stage_binary(ram/'disabled-bin',Path(rec['outputs']['kirari']['path']),module)
        diagnostic=stage_binary(ram/'diagnostic-bin',Path(rec['diagnostic_reader']['path']),module)
        dump(out/'identity.json',{'ram':str(ram),'patch':PATCH_SHA,'module':sha(module),'diagnostic':sha(diagnostic),
            'disabled':sha(stock),'model_sha256':MODEL_SHA,'source':str(SOURCE),'source_bytes':SOURCE.stat().st_size,
            'scope':'fonctionnel, aucune mesure de performance, aucune injection dans le binaire combiné'})
        result={}
        try:
            check(not plans(cache),'cache déjà présent')
            result['disabled']=phase(out,ram,env,'disabled',stock,False,False)
            check(not plans(cache),'voie OFF a produit des artefacts TFix')
            result['cold']=phase(out,ram,env,'cold',diagnostic,True,False)
            cold=plans(cache)
            check(len(cold)==5 and all('private2-tuned' in name for name in cold) and result['cold']['constructed'],
                  'vrai froid tuned cinq pièces non attesté')
            result['cold']['plans']=cold
            result['inject']=phase(out,ram,env,'inject',diagnostic,True,True)
            check(plans(cache)==cold and not result['inject']['constructed'],'cache chaud modifié/reconstruit')
            result['inject']['plans_unchanged']=True
            dump(out/'result.json',{'complete':True,'phases':result,'ram':str(ram)})
        finally:snapshot(out/'gpu-after.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    rec=preflight()
    if not a.local_authorized:print('CPU PASS: ABI, shaders, SHA deux lecteurs et module, modèle exact, aucun GPU')
    else:
        check(a.out is not None,'--out requis');gpu(a.out.resolve(),rec)
