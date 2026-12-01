"""Lecture diagnostique private4, OFF stock puis S1 tuned froid et chaud, mêmes gardes originales."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

job=Path(__file__).resolve().parent
root=job.parents[4]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
sys.path.insert(0,str(job.parent/'backend-private-corrected-v1'))
import qualify_combined_reader as c
import qualify_reader as q


def preflight():
    stage=json.loads((job/'stage-reader-receipt.json').read_text());prior=json.loads((job.parent/'backend-private-levels-v1/public-libs-stage-receipt.json').read_text())
    relink=json.loads((job/'relink-receipt.json').read_text())
    q.check(not stage['gpu'] and stage['abi']==relink['abi'] and stage['relink_sha256']==q.sha(job/'relink-receipt.json'),'stage/ABI')
    program=Path(stage['reader']['path']);module=Path(stage['module']['path']);assets=program.parent
    q.check(q.sha(program)==stage['reader']['sha256']==relink['unchanged_reader']['sha256'] and
            q.sha(module)==stage['module']['sha256']==relink['outputs']['kirari_backend_vulkan.so']['sha256'],'stage différent')
    for name,entry in prior['public_assets'].items():
        q.check(q.sha(entry['path'])==entry['sha256'],'actif public modifié')
        if name.startswith(('lib/','models/','fonts/','luts/')):q.check(q.sha(assets/name)==entry['sha256'],'actif stage différent')
    witness=json.loads((c.PUBLIC/'receipt.json').read_text());anchor=json.loads(c.ANCHOR.read_text());old=json.loads((c.PUBLIC/'warm-x2.result.json').read_text())
    q.check(witness['source_sha256']==c.SOURCE_SHA==q.sha(q.SOURCE) and witness['grade'] is False and witness['temporalfix']=='off' and
            old['metrics']['engine']=='vulkan' and not old['presentation']['validation'],'témoin public différent')
    stock=Path(witness['profile'])/'cache';fixed=anchor['fixed_cache'];seeds={}
    q.check(len(fixed)==2 and all(n.startswith('kirari/engines/vulkan/') for n in fixed),'deux plans stock attendus')
    for name,digest in fixed.items():
        p=stock/name;q.check(q.sha(p)==digest,'plan stock modifié')
        seeds[name.removeprefix('kirari/engines/')]={'path':str(p),'sha256':digest,'bytes':p.stat().st_size}
    q.check(all('temporalfix' not in name for name in seeds),'aucun TFix seed')
    compilation,provenance=c.compilation_caches(stock)
    models={}
    for flag,name in witness['models'].items():
        p=Path(name);relative=p.relative_to(Path(witness['commands']['warm-x2'][0]).parent)
        digest=q.sha(p);q.check(q.sha(assets/relative)==digest,'modèle reproduction différent');models[flag]={'relative':str(relative),'sha256':digest}
    cpu=json.loads((job/'preflight-s1.json').read_text())
    q.check(q.sha(assets/'models/temporalfix/temporalfix_s1_v1.1_op18_fp16.onnx')==cpu['source_sha256'],'source TFix différente')
    prior_ref=old['presentation']
    return {'gpu':False,'scope':'fonctionnel, diagnostic private4, grade OFF, mêmes flags no-shot-cuts, 6s 1080p×2 PTS220',
            'stage_sha256':q.sha(job/'stage-reader-receipt.json'),'isolated_preflight_sha256':q.sha(job/'preflight-s1.json'),
            'reader':str(program),'reader_sha256':q.sha(program),'module_sha256':q.sha(module),'public_lib_dir':str(Path(stage['public_assets'])/'lib'),
            'models':models,'source_sha256':c.SOURCE_SHA,'tfix_source_sha256':cpu['source_sha256'],'cache_namespace':'private4-public-stock-tuned',
            'seed_plans':seeds,'compilation_cache':compilation,'compilation_cache_provenance':provenance,'guards':c.GUARDS,'scratch_bytes':c.SCRATCH_BUDGET,
            'public_reference':{k:prior_ref[k] for k in ('fresh','feedback','first_pts_us','media_span_us','visible_fps','missing')},
            'phases':['off-stock','on-s1-cold','on-s1-warm'],'caps_seconds':[90,180,90]}


def play_bounded(argv,log,env,scratch,cap):
    watch=Path(env['XDG_CACHE_HOME'])/'kirari/present-stall.txt';original=c.generation(watch);deadline=time.monotonic()+cap
    with log.open('xb') as f,subprocess.Popen(argv,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True) as proc:
        try:
            while True:
                c.scratch_bound(scratch);q.check(time.monotonic()<deadline,f'délai {cap}s dépassé')
                now=c.generation(watch);q.check(now is None or now==original,'blocage présentation signalé')
                try:rc=proc.wait(timeout=min(.5,max(.01,deadline-time.monotonic())))
                except subprocess.TimeoutExpired:continue
                q.check(rc==0,f'lecteur exit {rc}');break
        finally:
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                proc.wait()


def validate(out,label,cold):
    # Même garde c.validate, exception limitée au plan TFix neuf attendu en froid.
    if not cold:return c.validate(out,label,label!='off-stock')
    log=(out/f'{label}.log').read_text(errors='strict');ev=c.presentation_evidence(str(out/label));g=c.GUARDS
    q.check(not ev['validation'] and ev['coverage']>=g['min_feedback'] and ev['first_pts_us']==g['first_pts_us'] and
            ev['media_span_us']>=g['min_media_span_us'] and ev['last_pts_us']<=g['max_last_pts_us'],'PTS/présentation insuffisants')
    q.check('backend Vulkan : NVIDIA GeForce RTX 4070 Ti' in log and c.ROUTE in log and 'SDR output' in log and
            'profil GPU · grade HDR' not in log and 'TensorRT 11.5 : bibliothèque chargée' not in log,'route/grade/sortie inattendue')
    q.check(not any(s in log for s in (q.MARK,q.REOPEN,q.SKIP,'SPAN refusé après la préparation','lecture sans elle','RIFE à la place','repli Vulkan')),'refus/repli')
    builds=re.findall(r'^.* construit en .+$',log,re.M)
    q.check(len(builds)==5 and all('private4-public-stock-tuned' in s and 'temporalfix_s1_' in s for s in builds) and
            all(sum(f'-{piece}-tfix-vk-private4-public-stock-tuned' in s for s in builds)==1 for piece in ('encode','bloc0','bloc1','bloc2','conf')),'froid hors 5 morceaux S1')
    motion=re.findall(r'RIFE ×2 : (\d+) paires, (\d+) interpolées',log);span=re.findall(r'profil GPU : moteur 3×1080×1920 · (\d+) mesures',log)
    present=re.findall(r'présentation : niveau wayland, (\d+) présentées, (\d+) revenues \((\d+) écartées\), (\d+) perdues',log)
    q.check(len(motion)==1 and int(motion[0][1])>=g['min_motion_passes'] and len(span)==1 and int(span[0])>0 and
            len(present)==1 and int(present[0][3])<=g['max_display_lost'],'compteurs exécution/présentation')
    tfix=re.findall(r'stabilisation temporelle : (\d+) passes, (\d+) reflétées à un bord, (\d+) ingestions brutes encodées une fois',log)
    q.check(c.T_FIX in log and len(tfix)==1 and int(tfix[0][0])>=g['min_tfix_passes'] and int(tfix[0][2])>=int(tfix[0][0]),'TFix non exécuté')
    cadence=re.findall(r'pertes de l.affichage (\d+).*?pertes du GPU (\d+)',log);q.check(len(cadence)==1,'compteurs de cadence absents')
    return {'presentation':ev,'motion_counts':list(map(int,motion[0])),'span_count':int(span[0]),'tfix_counts':list(map(int,tfix[0])),
            'cadence_losses':list(map(int,cadence[0])),'stage_logs':re.findall(r'profil GPU : ([^\n]+)',log),'builders':builds}


def run(out,contract):
    qual=json.loads((job/'gpu-s1-v1/summary.json').read_text())
    q.check(qual['complete'] and len(qual['phases'])==3 and all(x['outputs']['rgb']['pass'] for x in qual['phases'].values()),'oracle private4 fixe non acquis')
    q.check(out.parent==job and not out.exists() and shutil.disk_usage(up).free>1024**3,'sortie/espace')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(root/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();q.dump(out/'contract.json',contract);q.graphics_preflight(out);q.snapshot(out/'gpu-before.csv')
        scratch=Path(tempfile.mkdtemp(dir=up,prefix='kirari-tfix-catalog-reader.'));q.dump(out/'scratch.json',{'path':str(scratch),'budget_bytes':c.SCRATCH_BUDGET})
        env=q.player_environment(scratch);cache=Path(env['XDG_CACHE_HOME'])/'kirari/engines';program=Path(contract['reader']);assets=program.parent
        for name,i in contract['seed_plans'].items():
            dst=cache/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(i['path'],dst)
        stock={n:{k:i[k] for k in ('sha256','bytes')} for n,i in contract['seed_plans'].items()};q.check(q.plans(cache)==stock,'stock SHA')
        for name,i in contract['compilation_cache'].items():
            dst=Path(env['XDG_CACHE_HOME'])/name;dst.parent.mkdir(parents=True,exist_ok=True);q.check(not dst.exists(),'cache seed existant');shutil.copyfile(i['path'],dst);q.check(q.sha(dst)==i['sha256'],'cache seed SHA')
        q.dump(out/'identity.json',{'stock_plans':stock,'scratch_bytes':c.scratch_bound(scratch),'isolated_qualification_sha256':q.sha(job/'gpu-s1-v1/summary.json')})
        result={};warm=None
        try:
            for label,cap in zip(contract['phases'],contract['caps_seconds'],strict=True):
                enabled=label!='off-stock';cold=label=='on-s1-cold';folder=scratch/f'settings-{label}';c.settings(folder,enabled)
                e={k:v for k,v in env.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT','LD_LIBRARY_PATH')}
                if enabled:e['KIRARI_AB_TFIX_VK_PRIVATE']='1'
                e.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',LD_LIBRARY_PATH=contract['public_lib_dir'],SDL_VIDEODRIVER='wayland')
                argv=[str(program),'play',str(q.SOURCE),'--debug','--mute','--no-resume','--present=wayland','--window=1280x720',
                      '--seconds=6','--start=220','--work-height=1080','--sdr','--motion=rife','--no-span-native','--no-scene-map','--no-shot-cuts','--rife=2',
                      *[flag+str(assets/i['relative']) for flag,i in contract['models'].items()],f'--data-dir={folder}',f'--stats={out/label}.tsv']
                before=q.plans(cache);q.check(before==(stock if label!='on-s1-warm' else warm),'cache pré-phase inattendu')
                q.dump(out/f'{label}.command.json',{'argv':argv,'private_opt_in':enabled,'plans_before':before});(out/f'{label}.play.toml').write_text((folder/'play.toml').read_text())
                play_bounded(argv,out/f'{label}.log',e,scratch,cap);log=(out/f'{label}.log').read_text(errors='strict');q.check('pré-analyse des plans :' not in log,'shot-cuts')
                after=q.plans(cache);q.dump(out/f'{label}.cache.json',after)
                if cold:
                    additions=set(after)-set(stock);q.check(len(additions)==5 and all(contract['cache_namespace'] in n and contract['tfix_source_sha256'][:16] in n for n in additions) and
                                                         all(after[n]==v for n,v in stock.items()),'cinq plans neufs ou stock modifié');warm=after
                else:q.check(after==before,'cache chaud reconstruit/modifié')
                row=validate(out,label,cold);row['plans']=after;row['scratch_bytes']=c.scratch_bound(scratch)
                q.dump(out/f'{label}.result.json',row);result[label]=row;print(label,row['presentation']['fresh'],'fraîches',flush=True)
            q.dump(out/'result.json',{'complete':True,'results':result,'scope':contract['scope']})
        finally:q.snapshot(out/'gpu-after.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',required=True,type=Path);a=p.parse_args();contract=preflight()
    if a.local_authorized:run(a.out.resolve(),contract)
    else:q.dump(a.out.resolve(),contract);print('CPU PASS stock-only seed, private4 tuned cold partition, no GPU')
