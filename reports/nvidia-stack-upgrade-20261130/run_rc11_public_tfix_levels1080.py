#!/usr/bin/env python3
"""RC11 public exact : Normal/S2 et Strong/S3 demi-1080p, cinq plans froids puis cache seul."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tomllib

import run_rc11_public_motion1080 as motion

base=motion.base
LEVELS={'normal':(2,'temporalfix_s2_v1_op18_fp16.onnx'),'strong':(3,'temporalfix_s3_v1_op18_fp16.onnx')}
ROLES={'encode':'960x540','bloc0':'120x68','bloc1':'240x135','bloc2':'480x270','conf':'480x270'}
RIFE='models/rife/rife_v4.25.onnx'
SPAN='models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx'
PROFILE_LABEL='tfix-levels'
PLAN_NAME=re.compile(r'aji-v3-[0-9a-f]{64}\.engine\Z')
sys.path.insert(0,str(base.ROOT/'reports/portabilite-kirari-20261130'))
import tfix_portable_import as portable
sys.path.insert(0,str(base.ROOT/'tools/bench'))
from nvidia_ablation_e2e import presentation_evidence


def expected_pieces(app, level):
    n,filename=LEVELS[level];full=app/'models/temporalfix'/filename
    source_sha=base.sha(full)
    base.require(base.sha(base.STAGE/'models/temporalfix'/filename)==source_sha,'poids public divergent')
    rows={};manifests={}
    for old_sha,piece,digest in portable.manifests(n):
        base.require(old_sha==source_sha,'source statique de référence différente')
        role=piece.stem.rsplit('-',1)[1]
        base.require(role in ROLES and role not in rows,'rôle statique ambigu')
        rows[role]={'name':piece.name,'bytes':piece.stat().st_size,'sha256':digest,'shape':ROLES[role]}
        stem=piece.stem.removesuffix('-'+role)
        manifest=piece.with_name(stem+'.tfixfused')
        base.require(manifest.is_file(),'manifeste de référence absent')
        manifests[manifest.name]=base.sha(manifest)
    base.require(set(rows)==set(ROLES) and len(manifests)==2,'cinq pièces et deux manifestes attendus')
    return {'model':str(full),'source_sha256':source_sha,'pieces':rows,'manifests':manifests}


def plan_receipt(path,digest):
    base.require(path.is_file() and not path.is_symlink() and PLAN_NAME.fullmatch(path.name),f'plan non régulier {path}')
    proof=path.with_name(path.name+'.sha256')
    fields=proof.read_text().split()
    base.require(len(fields)==3 and fields[0]==digest and int(fields[1])==path.stat().st_size and
                 base.sha(path)==digest,f'reçu local non authentique {path.name}')
    return {'sha256':digest,'bytes':path.stat().st_size,'receipt_sha256':base.sha(proof)}


def prepare(out,work):
    motion.prepare(out,work)  # receipt du paquet public exact et des 11 plans historiques, pas de copie GPU
    receipt=json.loads((out/'receipt.json').read_text());app=Path(receipt['app'])
    witness=Path(receipt['cache_source'])
    seed={name:plan_receipt(witness/'engines'/name,digest) for name,digest in receipt['cache_hashes'].items()}
    common={key:{'path':str(app/rel),'sha256':base.sha(app/rel)} for key,rel in (('span',SPAN),('rife',RIFE))}
    for key,rel in (('span',SPAN),('rife',RIFE)):
        base.require(common[key]['sha256']==base.sha(base.STAGE/rel),'modèle public courant différent')
    levels={level:expected_pieces(app,level) for level in LEVELS}
    for proof in levels.values():
        base.require(not any((witness/'modeles'/name).exists() for name in proof['manifests']) and
                     not any((witness/'modeles'/row['name']).exists() for row in proof['pieces'].values()),
                     'pièces S2/S3 déjà présentes dans le témoin')
    base.dump(out/'tfix-contract.json',{'receipt_sha256':base.sha(out/'receipt.json'),'seed':seed,'common':common,
        'levels':levels,'scope':'préparation CPU uniquement; un seul profil 11 plans + cinq par preset',
        'grade':False,'work_height':1080,'factor':'2','start':220,'seconds':6})
    print('CPU PASS',len(seed),'plans témoin authentifiés; S2/S3 exacts, cinq pièces chacun; aucun profil ni GPU')


def validate_contract(out):
    r=json.loads((out/'receipt.json').read_text());c=json.loads((out/'tfix-contract.json').read_text())
    base.require(base.sha(out/'receipt.json')==c['receipt_sha256'] and len(c['seed'])==11,'contrat modifié')
    app=Path(r['app']);module=Path(r['module'])
    base.require(base.sha(module)==r['module_sha256'] and base.sha(Path(r['source']))==r['source_sha256'],'module/source différents')
    for path in (RIFE,SPAN):
        key='rife' if path==RIFE else 'span'
        base.require(base.sha(app/path)==c['common'][key]['sha256']==base.sha(base.STAGE/path),'modèle différent')
    for level,proof in c['levels'].items():base.require(expected_pieces(app,level)==proof,'oracle statique changé')
    for name,proof in c['seed'].items():
        base.require(plan_receipt(Path(r['cache_source'])/'engines'/name,proof['sha256'])==proof,'témoin changé')
    for proof in r['builder_assets'].values():base.require(base.sha(Path(proof['path']))==proof['sha256'],'actif constructeur modifié')
    return r,c


def config(profile,level):
    path=profile/'settings/play.toml';text=path.read_text()
    text,count=re.subn(r'^temporal_fix = "[^"]+"$',f'temporal_fix = "{level}"',text,flags=re.MULTILINE)
    base.require(count==1,'réglage TemporalFix absent/ambigu');path.write_text(text)
    validate_config(profile,level)


def validate_config(profile,level):
    cfg=tomllib.loads((profile/'settings/play.toml').read_text())
    base.require(cfg['image']['upscale'] and cfg['image']['span_precision']=='balanced' and
                 cfg['image']['temporal_fix']==level and not cfg['image']['temporal_fix_full'] and
                 not cfg['grade']['enabled'] and cfg['updates']['mode']=='never','config différente')


def phase(level,warm):return level+('-warm' if warm else '-cold')


def command(out,r,profile,level,warm):
    name=phase(level,warm);app=Path(r['app'])
    argv=[str(profile/'bin/kirari'),'play',r['source'],'--debug','--mute','--no-resume','--present=wayland',
          '--window=1280x720','--seconds=6','--start=220','--work-height=1080','--span-native','--no-scene-map',
          '--sdr','--motion=rife','--rife=2',f'--model={app/SPAN}',f'--rife-model={app/RIFE}',
          f'--data-dir={profile/"settings"}',f'--stats={out/name}.tsv',f'--bench-out={out/name}.toml']
    if warm:argv.append('--trt-cache-only')
    return argv


def parse_build_roles(log,proof):
    expected={row['name'].removesuffix('.onnx'):role for role,row in proof['pieces'].items()}
    matches=re.findall(r'\[prepare\] (\S+) (\d+x\d+) : construction de (aji-v3-[0-9a-f]{64}\.engine)',log)
    roles={}
    for stem,shape,name in matches:
        base.require(stem in expected,'construction hors TemporalFix attendu: '+stem)
        role=expected[stem]
        base.require(role not in roles and shape==ROLES[role],'construction doublon ou shape inattendue')
        roles[role]=name
    return roles


def verify_derived(profile,proof):
    models=profile/'cache/kirari/modeles'
    for name,digest in proof['manifests'].items():base.require(base.sha(models/name)==digest,'manifeste dérivé non identique')
    for row in proof['pieces'].values():
        p=models/row['name'];base.require(p.stat().st_size==row['bytes'] and base.sha(p)==row['sha256'],'pièce dérivée différente')


def inspect_cold(out,r,profile,level,proof,roles,after):
    folder=profile/'cache/kirari/engines';models=profile/'cache/kirari/modeles';dest=out/(level+'-plan-receipts');dest.mkdir()
    results={}
    for role,name in roles.items():
        path=folder/name;record=plan_receipt(path,after[name]);side=folder/(name+'.build.log');inspector=folder/(name+'.layers.json')
        first=side.read_text(errors='strict').splitlines()[0]
        m=re.fullmatch(r'&&&& RUNNING TensorRT\.trtexec \[TensorRT v110500\] \[b63\] # (.+)',first)
        base.require(m is not None,'constructeur officiel version/build non attesté')
        argv=shlex.split(m.group(1));builder=Path(r['builder_assets']['trtexec']['path']).resolve()
        base.require(Path(argv[0]).resolve()==builder and base.sha(builder)==r['builder_assets']['trtexec']['sha256'],
                     'constructeur utilisé différent')
        base.require([v.removeprefix('--onnx=') for v in argv if v.startswith('--onnx=')]==[str(models/proof['pieces'][role]['name'])] and
                     '--skipInference' in argv and '--profilingVerbosity=detailed' in argv and
                     any(v.startswith('--exportLayerInfo=') for v in argv),'source builder/Inspector différent')
        doc=json.loads(inspector.read_text());layers=doc.get('Layers');io=doc.get('I/O Tensors')
        base.require(isinstance(layers,list) and layers and isinstance(io,list) and io,'Inspector incomplet')
        record.update({'plan':name,'piece':proof['pieces'][role],'builder_argv':argv,'build_log_sha256':base.sha(side),
                       'inspector_sha256':base.sha(inspector),'layers':len(layers),
                       'reformats':sum('reformat' in str(x.get('LayerType','')).lower() for x in layers)})
        for src in (side,inspector,path.with_name(name+'.sha256')):shutil.copyfile(src,dest/(role+'-'+src.name))
        results[role]=record
    return results


def validate_phase(out,r,c,profile,level,warm):
    name=phase(level,warm);before_rec=json.loads((out/(name+'.command.json')).read_text())
    rc=int((out/(name+'.exit')).read_text())
    base.require(rc==0 and Path(before_rec['profile'])==profile,'phase/refus ou profil différent')
    argv=before_rec['argv'];base.require(argv==command(out,r,profile,level,warm),'commande différente')
    base.require(base.sha(profile/'bin/kirari_backend_tensorrt.so')==r['module_sha256'],'module différent')
    validate_config(profile,level)
    log=(out/(name+'.log')).read_text();data=tomllib.loads((out/(name+'.toml')).read_text())
    proof=c['levels'][level];folder=profile/'cache/kirari/engines';after=base.plan_hashes(folder);before=before_rec['plans_before']
    base.require(data['engine']=='tensorrt' and data['gpu']==base.GPU and data['work_height']==1080 and data['new_frames']>0 and
                 data['span_variant']=='FP16 native' and data['rife_model']=='rife_v4.25.onnx' and
                 f'stabilisation temporelle {level} fusionnée : {LEVELS[level][1]} en 1920x1080, réseau à demi-taille' in log and
                 'TemporalFix fusionné chargé : réseau 960×540, demi-taille' in log and 'RIFE fusionné chargé' in log and
                 'RIFE ×2 · rife_v4.25 fused' in log and 'SPAN FP16 natif chargé' in log and
                 'backend tensorrt (NVIDIA GeForce RTX 4070 Ti) depuis bin/kirari_backend_tensorrt.so' in log and
                 'profil GPU · grade HDR' not in log,'chaîne attendue non confirmée')
    base.require('TensorRT 110500 sur' in log or 'TensorRT 11.5' in log,'runtime 11.5 non confirmé')
    counter=re.findall(r'stabilisation temporelle : (\d+) passes, (\d+) reflétées à un bord, (\d+) ingestions brutes encodées une fois',log)
    base.require(len(counter)==1,'compteurs fenêtre/encodeur absents ou ambigus')
    passes,mirrored,encodes=map(int,counter[0]);base.require(passes>0 and encodes>0 and mirrored<=passes,'compteurs TFix invalides')
    graph=re.findall(r'TemporalFix fusionné : graphes CUDA, (\d+) rejeux, (\d+) captures, (\d+) refusées, (\d+) rejeux refusés, (\d+) lancements directs faute de place',log)
    base.require(len(graph)==1,'compteurs graphes CUDA absents');replays,captures,refused,rerun_refused,direct=map(int,graph[0])
    base.require(replays+captures+direct>0 and refused==rerun_refused==0,'refus graphes CUDA')
    stages={x['name']:x for x in data.get('gpu_stage',[])}
    for kind in ('encodeur','fenêtre'):
        item=stages.get(f'TemporalFix fusionné {kind} 1920×1080')
        base.require(item and item['count']>0 and math.isfinite(item['median_ms']) and math.isfinite(item['p95_ms']),'profil TFix incomplet')
    ev=presentation_evidence(str(out/name));base.require(not ev['validation'] and 219000000<=ev['first_pts_us']<=221000000,'présentation/PTS invalide')
    base.require(all(after.get(k)==v for k,v in before.items()) and all(after.get(k)==v['sha256'] for k,v in c['seed'].items()),'ancien plan modifié')
    verify_derived(profile,proof)
    roles=parse_build_roles(log,proof)
    if warm:
        base.require(after==before and not roles and 'constructeur désactivé' in log and 'construction de aji-v3-' not in log,'cache chaud reconstruit')
        cold=json.loads((out/(level+'-cold.result.json')).read_text())
        records=cold['new_plans']
        for rec in records.values():
            got=plan_receipt(folder/rec['plan'],rec['sha256'])
            base.require(all(got[k]==rec[k] for k in got),'reçu chaud différent')
    else:
        base.require(set(roles)==set(ROLES) and set(roles.values())==set(after)-set(before) and len(after)==len(before)+5,'cinq plans neufs exacts attendus')
        records=inspect_cold(out,r,profile,level,proof,roles,after)
    result={'metrics':data,'presentation':ev,'tf_counters':{'passes':passes,'mirrored':mirrored,'encodes':encodes,
        'graph_replays':replays,'graph_captures':captures,'graph_refused':refused,'graph_replay_refused':rerun_refused,'direct':direct},
        'plans_before':before,'plans_after':after,'new_plans':records,'grade':False,'scope':'public 1080p, bureau actif, fonctionnel'}
    base.dump(out/(name+'.result.json'),result)
    print(name,data['new_frames'],ev['feedback'],'TFix',passes,'encodes',encodes,'plans',len(after),flush=True)


def run_phase(out,r,c,profile,level,warm):
    name=phase(level,warm);engines=profile/'cache/kirari/engines';config(profile,level)
    before=base.plan_hashes(engines);argv=command(out,r,profile,level,warm)
    for proc in ('kirari','trtexec','nvcc'):
        base.require(subprocess.run(['pgrep','-x',proc],stdout=subprocess.DEVNULL).returncode==1,f'processus concurrent {proc}')
    env={**os.environ,'HOME':str(profile),'TMPDIR':str(profile/'tmp'),'TMP':str(profile/'tmp'),'TEMP':str(profile/'tmp'),
         'XDG_DATA_HOME':str(profile/'data'),'XDG_CONFIG_HOME':str(profile/'config'),'XDG_CACHE_HOME':str(profile/'cache'),
         'XDG_STATE_HOME':str(profile/'state'),'LD_LIBRARY_PATH':f'{profile/"bin/lib"}:{profile/"bin"}','SDL_VIDEODRIVER':'wayland'}
    for key in list(env):
        if key.startswith('KIRARI_AB_') or key in ('LD_PRELOAD','LD_AUDIT'):env.pop(key,None)
    base.dump(out/(name+'.command.json'),{'argv':argv,'profile':str(profile),'plans_before':before})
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
    if reason: (out/(name+'.refused.txt')).write_text(reason+'\n')
    validate_phase(out,r,c,profile,level,warm)


def exercise(out,work,levels,resume):
    r,c=validate_contract(out);profile=work/f'profile-{out.name}-{PROFILE_LABEL}'
    if not profile.exists():
        base.require(not resume and not (out/'profile.json').exists(),'profil à reprendre absent')
        profile=motion.profile_for(work,r,PROFILE_LABEL,out)
        base.dump(out/'profile.json',{'path':str(profile),'label':PROFILE_LABEL,'seed':r['cache_hashes']})
    else:base.require(json.loads((out/'profile.json').read_text())['path']==str(profile),'profil différent')
    expected=dict(r['cache_hashes']);completed=set()
    for level in LEVELS:
        warmfile=out/(level+'-warm.result.json');coldfile=out/(level+'-cold.result.json')
        if warmfile.exists():
            old=json.loads(warmfile.read_text());expected.update({v['plan']:v['sha256'] for v in old['new_plans'].values()});completed.add(level)
        elif coldfile.exists():
            base.require(resume and level==levels[0] and not (out/(level+'-warm.log')).exists(),'froid non repris explicitement')
            old=json.loads(coldfile.read_text());expected.update({v['plan']:v['sha256'] for v in old['new_plans'].values()})
        else:
            base.require(not (out/(level+'-cold.log')).exists(),'phase partielle conservée, aucun reroll')
    base.require(base.plan_hashes(profile/'cache/kirari/engines')==expected,'cache privé incohérent')
    for level in levels:
        base.require(level not in completed,'preset déjà qualifié, aucun reroll')
        if not resume:
            proof=c['levels'][level];models=profile/'cache/kirari/modeles'
            base.require(not any((models/n).exists() for n in proof['manifests']) and
                         not any((models/x['name']).exists() for x in proof['pieces'].values()),'dérivés déjà présents')
            run_phase(out,r,c,profile,level,False)
        run_phase(out,r,c,profile,level,True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group(required=True);m.add_argument('--prepare-only',action='store_true');m.add_argument('--local-authorized',action='store_true')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--case',choices=LEVELS,action='append');p.add_argument('--resume-warm',action='store_true')
    a=p.parse_args();out=a.out.resolve();base.require(out.parent==base.UP,'sortie hors chantier');work=base.scratch()
    levels=a.case or list(LEVELS);base.require(len(set(levels))==len(levels) and (not a.resume_warm or len(levels)==1),'reprise/cas ambigu')
    if a.prepare_only:
        base.require(not a.resume_warm and not a.case,'prévol complet sans options de phase');prepare(out,work)
    else:
        with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a1,(base.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as a2:
            for lock in (a1,a2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            exercise(out,work,levels,a.resume_warm)

if __name__=='__main__':main()
