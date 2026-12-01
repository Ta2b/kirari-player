#!/usr/bin/env python3
"""RC11 public : Strong pleine taille 1080p, seul delta après 21 plans demi qualifiés."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import tomllib

import run_rc11_public_tfix_levels1080 as half

base=half.base
PRIOR=base.UP/'rc11-public-tfix-levels1080-v1'
REFERENCE=Path('/home/ta2b/.cache/kirari/modeles')  # lecture seule, aucune copie de plans utilisateur
SHAPES={'encode':(1,3,1080,1920),'bloc0':(6,15,135,240),'bloc1':(6,26,270,480),
        'bloc2':(6,26,540,960),'conf':(6,25,540,960)}
LEVEL='strong';MODEL=half.LEVELS[LEVEL][1]


def expected_full(r):
    model=Path(r['app'])/'models/temporalfix'/MODEL;digest=base.sha(model)
    base.require(digest==base.sha(base.STAGE/'models/temporalfix'/MODEL),'poids S3 différents')
    proof={'model':str(model),'source_sha256':digest,'pieces':{},'manifests':{}}
    for role,count in (('encoder',1),('window',4)):
        manifest=REFERENCE/f'{model.stem}-fusion1-{role}-1080x1920-{digest[:16]}.tfixfused'
        lines=manifest.read_text().splitlines();base.require(lines[:4]==['kirari-tfix-fused 1',f'role {role}','size 1080 1920','half 0'],'manifest full invalide')
        names=[v.split(maxsplit=1)[1] for v in lines if v.startswith('piece ')]
        sizes=next(v.split()[1:] for v in lines if v.startswith('sizes '));hashes=next(v.split()[1:] for v in lines if v.startswith('digests '))
        base.require(len(names)==len(sizes)==len(hashes)==count,'pièces full différentes')
        proof['manifests'][manifest.name]=base.sha(manifest)
        for name,size,sha in zip(names,sizes,hashes):
            base.require(Path(name).name==name,'chemin pièce non local')
            piece=REFERENCE/name;kind=piece.stem.rsplit('-',1)[1];shape=SHAPES[kind]
            base.require(piece.stat().st_size==int(size) and base.sha(piece)==sha and kind not in proof['pieces'],'pièce full différente')
            proof['pieces'][kind]={'name':name,'bytes':int(size),'sha256':sha,'shape':f'{shape[3]}x{shape[2]}','input_nchw':list(shape)}
    base.require(set(proof['pieces'])==set(SHAPES) and len(proof['manifests'])==2,'inventaire full')
    return proof


def prior_state(work):
    r,c=half.validate_contract(PRIOR)
    hs={};seed=dict(r['cache_hashes'])
    for level in ('normal','strong'):
        cold=json.loads((PRIOR/(level+'-cold.result.json')).read_text());warm=json.loads((PRIOR/(level+'-warm.result.json')).read_text())
        base.require(not cold['presentation']['validation'] and not warm['presentation']['validation'] and
                     len(cold['new_plans'])==5 and cold['new_plans']==warm['new_plans'] and
                     cold['plans_after']==warm['plans_after'] and warm['plans_before']==warm['plans_after'],'niveau demi non qualifié')
        hs.update({v['plan']:v['sha256'] for v in warm['new_plans'].values()})
    seed.update(hs);base.require(len(seed)==21,'21 plans attendus')
    p=Path(json.loads((PRIOR/'profile.json').read_text())['path'])
    base.require(p==work/f'profile-{PRIOR.name}-{half.PROFILE_LABEL}' and p.is_dir(),'profil demi privé absent')
    return r,p,seed


def prepare(out,work):
    base.require(not out.exists(),'sortie existante');r,p,seed=prior_state(work);engines=p/'cache/kirari/engines'
    base.require(base.plan_hashes(engines)==seed,'cache demi modifié')
    proof=expected_full(r);models=p/'cache/kirari/modeles'
    base.require(not any((models/n).exists() for n in proof['manifests']) and
                 not any((models/x['name']).exists() for x in proof['pieces'].values()),'full déjà dérivé')
    out.mkdir()
    # Import/inférence CPU sur références indépendantes, sans exécution Vulkan ni GPU.
    info=base.UP/'build/src/gpu/vulkan/backend/kirari_onnx_info'
    for role,row in proof['pieces'].items():
        argv=[str(info),str(REFERENCE/row['name']),'--no-passes']
        x=subprocess.run(argv,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=30)
        (out/(role+'-cpu-shape.log')).write_text(x.stdout)
        shape='['+','.join(map(str,row['input_nchw']))+']'
        base.require(x.returncode==0 and any('entrée' in line and 'F16 '+shape in line for line in x.stdout.splitlines()),'shape CPU différente')
    records={name:half.plan_receipt(engines/name,digest) for name,digest in seed.items()}
    base.dump(out/'full-contract.json',{'prior_receipt_sha256':base.sha(PRIOR/'receipt.json'),'prior_contract_sha256':base.sha(PRIOR/'tfix-contract.json'),
        'profile':str(p),'seed':records,'full':proof,'shape_tool_sha256':base.sha(info),'scope':'CPU, aucune copie de profil/plan ni GPU'})
    print('CPU PASS Strong full, cinq shapes et pièces, 21 plans existants; aucun GPU')


def contract(out,work):
    r,p,seed=prior_state(work);c=json.loads((out/'full-contract.json').read_text())
    base.require(c['profile']==str(p) and c['prior_receipt_sha256']==base.sha(PRIOR/'receipt.json') and
                 c['prior_contract_sha256']==base.sha(PRIOR/'tfix-contract.json') and c['full']==expected_full(r) and
                 {k:v['sha256'] for k,v in c['seed'].items()}==seed,'contrat changé')
    for n,rec in c['seed'].items():base.require(half.plan_receipt(p/'cache/kirari/engines'/n,rec['sha256'])==rec,'témoin demi changé')
    return r,p,c


def config(profile):
    path=profile/'settings/play.toml';text=path.read_text()
    text,n=re.subn(r'^temporal_fix = "[^"]+"$','temporal_fix = "strong"',text,flags=re.MULTILINE)
    text,k=re.subn(r'^temporal_fix_full = (?:true|false)$','temporal_fix_full = true',text,flags=re.MULTILINE)
    base.require(n==k==1,'réglage full ambigu');path.write_text(text);validate_config(profile)


def validate_config(profile):
    cfg=tomllib.loads((profile/'settings/play.toml').read_text())
    base.require(cfg['image']['upscale'] and cfg['image']['span_precision']=='balanced' and
                 cfg['image']['temporal_fix']=='strong' and cfg['image']['temporal_fix_full'] and
                 not cfg['grade']['enabled'] and cfg['updates']['mode']=='never','config full différente')


def parse_roles(log,proof):
    expected={x['name'].removesuffix('.onnx'):role for role,x in proof['pieces'].items()};got={}
    for stem,shape,name in re.findall(r'\[prepare\] (\S+) (\d+x\d+) : construction de (aji-v3-[0-9a-f]{64}\.engine)',log):
        base.require(stem in expected,'construction étrangère');role=expected[stem]
        base.require(role not in got and proof['pieces'][role]['shape']==shape,'rôle/shape différent');got[role]=name
    return got


def validate(out,r,p,c,warm):
    name=half.phase(LEVEL,warm);proof=c['full'];before_rec=json.loads((out/(name+'.command.json')).read_text())
    base.require(int((out/(name+'.exit')).read_text())==0 and Path(before_rec['profile'])==p and
                 before_rec['argv']==half.command(out,r,p,LEVEL,warm),'phase full refusée/commande différente')
    validate_config(p);base.require(base.sha(p/'bin/kirari_backend_tensorrt.so')==r['module_sha256'],'module modifié')
    data=tomllib.loads((out/(name+'.toml')).read_text());log=(out/(name+'.log')).read_text()
    # La version pleine taille n'a *aucun suffixe* demi-taille dans ces deux logs RC11.
    app_lines=[x for x in log.splitlines() if 'stabilisation temporelle strong fusionnée :' in x]
    engine_lines=[x for x in log.splitlines() if 'TemporalFix fusionné chargé : réseau' in x]
    base.require(len(app_lines)==len(engine_lines)==1 and app_lines[0].endswith(f'{MODEL} en 1920x1080') and
                 engine_lines[0].endswith('réseau 1920×1080'),'Strong full réellement non attesté')
    base.require(data['engine']=='tensorrt' and data['gpu']==base.GPU and data['work_height']==1080 and data['new_frames']>0 and
                 data['span_variant']=='FP16 native' and data['rife_model']=='rife_v4.25.onnx' and
                 'RIFE fusionné chargé' in log and 'RIFE ×2 · rife_v4.25 fused' in log and 'SPAN FP16 natif chargé' in log and
                 'backend tensorrt (NVIDIA GeForce RTX 4070 Ti) depuis bin/kirari_backend_tensorrt.so' in log and
                 'profil GPU · grade HDR' not in log and ('TensorRT 110500 sur' in log or 'TensorRT 11.5' in log),'chaîne différente')
    counter=re.findall(r'stabilisation temporelle : (\d+) passes, (\d+) reflétées à un bord, (\d+) ingestions brutes encodées une fois',log)
    base.require(len(counter)==1,'compteurs TFix');passes,mirrored,encodes=map(int,counter[0])
    base.require(passes>0 and encodes>0 and mirrored<=passes,'compteurs invalides')
    graph=re.findall(r'TemporalFix fusionné : graphes CUDA, (\d+) rejeux, (\d+) captures, (\d+) refusées, (\d+) rejeux refusés, (\d+) lancements directs faute de place',log)
    base.require(len(graph)==1,'compteurs graphes');replays,captures,refused,rerun_refused,direct=map(int,graph[0])
    base.require(replays+captures+direct>0 and refused==rerun_refused==0,'refus graphes')
    stages={x['name']:x for x in data.get('gpu_stage',[])}
    for kind in ('encodeur','fenêtre'):
        item=stages.get(f'TemporalFix fusionné {kind} 1920×1080')
        base.require(item and item['count']>0 and math.isfinite(item['median_ms']) and math.isfinite(item['p95_ms']),'profil incomplet')
    ev=half.presentation_evidence(str(out/name));base.require(not ev['validation'] and 219000000<=ev['first_pts_us']<=221000000,'présentation/PTS')
    folder=p/'cache/kirari/engines';before=before_rec['plans_before'];after=base.plan_hashes(folder)
    base.require(all(after.get(k)==v for k,v in before.items()),'ancien plan modifié')
    for n,rec in c['seed'].items():base.require(half.plan_receipt(folder/n,rec['sha256'])==rec,'plan témoin modifié')
    half.verify_derived(p,proof);roles=parse_roles(log,proof)
    if warm:
        base.require(after==before and not roles and 'constructeur désactivé' in log and 'construction de aji-v3-' not in log,'chaud reconstruit')
        records=json.loads((out/'strong-cold.result.json').read_text())['new_plans']
        for rec in records.values():
            got=half.plan_receipt(folder/rec['plan'],rec['sha256']);base.require(all(got[k]==rec[k] for k in got),'reçu chaud modifié')
    else:
        base.require(len(before)==21 and len(after)==26 and set(roles)==set(SHAPES) and set(roles.values())==set(after)-set(before),'cinq plans full exacts attendus')
        records=half.inspect_cold(out,r,p,LEVEL,proof,roles,after)
    base.dump(out/(name+'.result.json'),{'metrics':data,'presentation':ev,'tf_counters':{'passes':passes,'mirrored':mirrored,
        'encodes':encodes,'graph_replays':replays,'graph_captures':captures,'graph_refused':refused,'graph_replay_refused':rerun_refused,'direct':direct},
        'plans_before':before,'plans_after':after,'new_plans':records,'grade':False,'temporal_fix_full':True,'scope':'public 1080p full, fonctionnel'})
    print(name,'full',data['new_frames'],ev['feedback'],'TFix',passes,'encodes',encodes,'plans',len(after),flush=True)


def run_phase(out,r,p,c,warm):
    name=half.phase(LEVEL,warm);config(p);before=base.plan_hashes(p/'cache/kirari/engines');argv=half.command(out,r,p,LEVEL,warm)
    for proc in ('kirari','trtexec','nvcc'):
        base.require(subprocess.run(['pgrep','-x',proc],stdout=subprocess.DEVNULL).returncode==1,f'processus {proc} concurrent')
    env={**os.environ,'HOME':str(p),'TMPDIR':str(p/'tmp'),'TMP':str(p/'tmp'),'TEMP':str(p/'tmp'),'XDG_DATA_HOME':str(p/'data'),
         'XDG_CONFIG_HOME':str(p/'config'),'XDG_CACHE_HOME':str(p/'cache'),'XDG_STATE_HOME':str(p/'state'),
         'LD_LIBRARY_PATH':f'{p/"bin/lib"}:{p/"bin"}','SDL_VIDEODRIVER':'wayland'}
    for key in list(env):
        if key.startswith('KIRARI_AB_') or key in ('LD_PRELOAD','LD_AUDIT'):env.pop(key,None)
    base.dump(out/(name+'.command.json'),{'argv':argv,'profile':str(p),'plans_before':before,'temporal_fix_full':True})
    log_path=out/(name+'.log');deadline=time.monotonic()+(90 if warm else 480);reason=None
    with log_path.open('x') as log, subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True) as child:
        while child.poll() is None:
            text=log_path.read_text(errors='replace')
            if ('[app] [info] backend vulkan ' in text or 'stabilisation temporelle fusionnée refusée' in text or
                'stabilisation temporelle refusée (' in text or 'stabilisation temporelle refusée plus tôt' in text):
                reason='route/refus TemporalFix';break
            if time.monotonic()>=deadline:reason='timeout';break
            time.sleep(.25)
        if reason:
            try:os.killpg(child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                child.wait(timeout=5)
        rc=child.returncode
    (out/(name+'.exit')).write_text(str(rc if not reason else 124 if reason=='timeout' else 125)+'\n')
    if reason:(out/(name+'.refused.txt')).write_text(reason+'\n')
    validate(out,r,p,c,warm)


def exercise(out,work,resume):
    r,p,c=contract(out,work);current=base.plan_hashes(p/'cache/kirari/engines');old={k:v['sha256'] for k,v in c['seed'].items()}
    base.require(not (out/'strong-warm.log').exists(),'chaud existant, aucun reroll')
    if resume:
        cold=json.loads((out/'strong-cold.result.json').read_text());old.update({v['plan']:v['sha256'] for v in cold['new_plans'].values()})
        base.require(current==old and len(current)==26,'froid non admis ou remplacé')
    else:
        base.require(current==old and not (out/'strong-cold.log').exists(),'cache préexistant/phase partielle')
        models=p/'cache/kirari/modeles';proof=c['full']
        base.require(not any((models/n).exists() for n in proof['manifests']) and not any((models/v['name']).exists() for v in proof['pieces'].values()),'full déjà dérivé')
        run_phase(out,r,p,c,False)
    run_phase(out,r,p,c,True)


def main():
    p=argparse.ArgumentParser(description=__doc__);m=p.add_mutually_exclusive_group(required=True)
    m.add_argument('--prepare-only',action='store_true');m.add_argument('--local-authorized',action='store_true')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--resume-warm',action='store_true');a=p.parse_args()
    out=a.out.resolve();base.require(out.parent==base.UP,'sortie hors chantier');work=base.scratch()
    if a.prepare_only:base.require(not a.resume_warm,'prévol/reprise incompatibles');prepare(out,work)
    else:
        with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(base.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
            for lock in (l1,l2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            exercise(out,work,a.resume_warm)

if __name__=='__main__':main()
