#!/usr/bin/env python3
"""Qualification privée du reçu conf Strong full, une reconstruction seulement, aucun GPU en --prepare."""
import argparse
import fcntl
import json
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

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
import run_rc11_public_tfix_full1080 as full
half=full.half;base=half.base
ORIGINAL=base.UP/'rc11-public-tfix-full1080-v1'
PRIOR=full.PRIOR
CONF='aji-v3-2e0353e7b98574ba7d1e05ac3b77b3be2d5fe4112b46c4cf8496a75462f20fb6.engine'
BAD_SHA='d202b103a29716ae099a29e61ef77f0c9e99ddc7f51626a6829eaca23495e8d3'
RTX='GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31'
PREP=HERE/'preflight-v1.json'
PRIVATE=Path('/dev/shm/kirari-builder-receipts-reader-v1')
MIB=1024**2


def require(ok,msg):base.require(ok,msg)
def sha(p):return base.sha(p)
def dump(p,obj):base.dump(p,obj)
def safe_file(p):return p.is_file() and not p.is_symlink()


def snapshot(folder,expected):
    got=base.plan_hashes(folder)
    require(set(got)==set(expected),f'inventaire différent : {set(got)^set(expected)}')
    rows={}
    for name in sorted(got):
        p=folder/name;require(safe_file(p),f'plan non régulier {p}')
        row={'sha256':got[name],'bytes':p.stat().st_size,'sidecars':{}}
        for suffix in ('.sha256','.build.log','.layers.json'):
            leaf=p.with_name(name+suffix)
            require(not leaf.exists() or safe_file(leaf),f'sidecar non régulier {leaf}')
            row['sidecars'][suffix]={'bytes':leaf.stat().st_size,'sha256':sha(leaf)} if leaf.exists() else None
        rows[name]=row
    return rows


def original_identity():
    c=json.loads((ORIGINAL/'full-contract.json').read_text());r=json.loads((PRIOR/'receipt.json').read_text())
    require(sha(PRIOR/'receipt.json')==c['prior_receipt_sha256'] and sha(PRIOR/'tfix-contract.json')==c['prior_contract_sha256'],'contract prior')
    profile=Path(c['profile']);require(profile.parent==base.scratch() and profile!=PRIVATE,'profil témoin')
    folder=profile/'cache/kirari/engines';seed=c['seed'];require(len(seed)==21,'seed 21')
    good={}
    for name,row in seed.items():
        require(half.plan_receipt(folder/name,row['sha256'])==row,f'seed altéré {name}')
        good[name]=row['sha256']
    archived=ORIGINAL/'strong-plan-receipts';roles={}
    for role in ('encode','bloc0','bloc1','bloc2'):
        files=list(archived.glob(role+'-*.engine.sha256'));require(len(files)==1,f'archive {role}')
        path=files[0];name=path.name.removeprefix(role+'-').removesuffix('.sha256');digest=path.read_text().split()[0]
        require(name not in good and name!=CONF,'archive doublon')
        local=half.plan_receipt(folder/name,digest)
        require(local['receipt_sha256']==sha(path),'sidecar archive différent')
        for suffix in ('.build.log','.layers.json'):
            require(sha(archived/(role+'-'+name+suffix))==sha(folder/(name+suffix)),f'archive {role}{suffix} différente')
        good[name]=digest;roles[role]=name
    require(len(good)==25 and sha(folder/CONF)==BAD_SHA,'25+conf identité')
    expected={**good,CONF:BAD_SHA};plans=snapshot(folder,expected)
    require(all(plans[n]['sha256']==v for n,v in expected.items()),'plan changé')
    bad=plans[CONF];require(bad['bytes']==146132 and bad['sidecars']['.sha256'] is None and
            bad['sidecars']['.build.log']['bytes']==24576 and bad['sidecars']['.layers.json']['bytes']==0,'conf observation modifiée')
    for key,suffix in (('build','.build.log'),('layers','.layers.json')):
        p=ORIGINAL/'failure-artifacts'/('observed-conf'+suffix)
        require(sha(p)==bad['sidecars'][suffix]['sha256'],'preuve conf altérée')
    full.validate_config(profile);require(sha(Path(r['source']))==r['source_sha256'],'source vidéo modifiée')
    for label,a in r['builder_assets'].items():require(sha(Path(a['path']))==a['sha256'],f'actif {label} changé')
    half.verify_derived(profile,c['full'])
    require(sha(Path(c['full']['model']))==c['full']['source_sha256'],'modèle Strong public changé')
    models=profile/'cache/kirari/modeles';derived={str(p.relative_to(models)):sha(p) for p in models.rglob('*') if safe_file(p)}
    require(not any(p.is_symlink() for p in models.rglob('*')),'modèles cache symlink')
    cfg={n:sha(profile/'settings'/n) for n in ('play.toml','settings.toml')}
    timing={p.name:sha(p) for p in folder.glob('aji-timing-*.cache') if safe_file(p)}
    return {'scope':'CPU contract only, original untouched; single suspect conf; GPU not authorized by preflight',
            'profile':str(profile),'source':r['source'],'source_sha256':r['source_sha256'],
            'full_contract_sha256':sha(ORIGINAL/'full-contract.json'),'original_command_sha256':sha(ORIGINAL/'strong-cold.command.json'),
            'plans':plans,'good25':good,'four_full_roles':roles,'conf':CONF,'conf_source':c['full']['pieces']['conf'],
            'full':c['full'],'app':r['app'],'assets':r['builder_assets'],'derived':derived,'settings':cfg,'timing':timing}


def clone(contract,app,module,app_sha,module_sha):
    old=Path(contract['profile']);require(not PRIVATE.exists() and shutil.disk_usage(PRIVATE.parent).free>2*1024**3,'scratch absent / min 2GiB')
    require(safe_file(app) and safe_file(module) and sha(app)==app_sha and sha(module)==module_sha,'binaires privés non attestés')
    PRIVATE.mkdir(mode=0o700)
    for n in ('cache','config','data','state','tmp','settings','bin'):(PRIVATE/n).mkdir()
    binary=PRIVATE/'bin';shutil.copy2(app,binary/'kirari');shutil.copy2(module,binary/'kirari_backend_tensorrt.so')
    for p in (old/'bin').iterdir():
        if p.name in ('kirari','kirari_backend_tensorrt.so','trtexec'):continue
        require(p.is_symlink(),f'actif public inattendu {p}')
        (binary/p.name).symlink_to(p.resolve(strict=True),target_is_directory=p.is_dir())
    for n,a in contract['assets'].items():
        if n=='trtexec':continue
        require(sha(binary/n)==a['sha256'],f'actif clone {n}')
    source=old/'cache/kirari';dest=PRIVATE/'cache/kirari';dest.mkdir()
    shutil.copytree(source/'modeles',dest/'modeles',copy_function=shutil.copy2)
    shutil.copy2(source/'shaders.cache',dest/'shaders.cache')
    engines=dest/'engines';engines.mkdir()
    for p in (source/'engines').iterdir():
        require(safe_file(p),f'entrée cache non régulière {p}')
        # Pas de timing cache sur le clone : une tentative de construction conf maximum, sans retry automatique.
        if p.name.endswith(('.key-lock','.build-lock')) or p.name.startswith('aji-timing-'):continue
        shutil.copy2(p,engines/p.name)
    for n in ('play.toml','settings.toml'):shutil.copy2(old/'settings'/n,PRIVATE/'settings'/n)
    path=PRIVATE/'settings/play.toml';text=path.read_text();new,count=re.subn(r'^install_dir = .+$',f'install_dir = {json.dumps(str(PRIVATE/"settings/moteurs"))}',text,flags=re.MULTILINE)
    require(count==1,'install_dir ambigu');path.write_text(new);full.validate_config(PRIVATE)
    require(sha(binary/'kirari')==app_sha and sha(binary/'kirari_backend_tensorrt.so')==module_sha,'copies binaires')
    require(snapshot(engines,contract['plans'])==contract['plans'],'clone plans différents')
    require(not list(engines.glob('aji-timing-*.cache')) and not (binary/'trtexec').exists(),'cache timing / builder présent')
    require(sum(p.stat().st_size for p in PRIVATE.rglob('*') if safe_file(p))<512*MIB,'scratch initial >512MiB')
    return engines


def command(out,label,contract,cache_only):
    argv=json.loads((ORIGINAL/'strong-cold.command.json').read_text())['argv']
    require(argv[2]==contract['source'],'commande source')
    argv[0]=str(PRIVATE/'bin/kirari')
    for i,a in enumerate(argv):
        if a.startswith('--data-dir='):argv[i]=f'--data-dir={PRIVATE/"settings"}'
        elif a.startswith('--stats='):argv[i]=f'--stats={out/label}.tsv'
        elif a.startswith('--bench-out='):argv[i]=f'--bench-out={out/label}.toml'
    require('--trt-cache-only' not in argv,'commande historique inattendue')
    if cache_only:argv.append('--trt-cache-only')
    return argv


def run_phase(out,label,contract,cache_only,expect_tfix):
    for proc in ('kirari','trtexec','nvcc'):
        require(subprocess.run(['pgrep','-x',proc],stdout=subprocess.DEVNULL).returncode==1,f'processus concurrent {proc}')
    argv=command(out,label,contract,cache_only)
    env=dict(os.environ,TMPDIR=str(PRIVATE/'tmp'),TMP=str(PRIVATE/'tmp'),TEMP=str(PRIVATE/'tmp'),
             XDG_DATA_HOME=str(PRIVATE/'data'),XDG_CONFIG_HOME=str(PRIVATE/'config'),XDG_CACHE_HOME=str(PRIVATE/'cache'),
             XDG_STATE_HOME=str(PRIVATE/'state'),LD_LIBRARY_PATH=f'{PRIVATE/"bin/lib"}:{PRIVATE/"bin"}',SDL_VIDEODRIVER='wayland')
    for key in list(env):
        if key.startswith('KIRARI_AB_') or key in ('LD_PRELOAD','LD_AUDIT','LD_DEBUG','LD_DEBUG_OUTPUT'):env.pop(key,None)
    dump(out/(label+'.command.json'),{'argv':argv,'profile':str(PRIVATE),'cache_only':cache_only,'builder_present':(PRIVATE/'bin/trtexec').exists()})
    log_path=out/(label+'.log');deadline=time.monotonic()+(90 if cache_only else 240);reason=None
    with log_path.open('x') as log,subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True) as child:
        while child.poll() is None:
            text=log_path.read_text(errors='replace')
            builds=re.findall(r'\[prepare\] (\S+) (\d+x\d+) : construction de (aji-v3-[0-9a-f]{64}\.engine)',text)
            if cache_only and builds:reason='constructeur interdit'
            elif not cache_only and (len(builds)>1 or any(b[2]!=CONF for b in builds)):reason='construction étrangère ou doublon'
            elif not cache_only and 'nouvel essai sans lui' in text:reason='retry interdit'
            elif '[app] [info] backend vulkan ' in text:reason='repli backend non demandé'
            elif expect_tfix and ('stabilisation temporelle fusionnée refusée' in text or 'stabilisation temporelle refusée (' in text):reason='repli TFix pendant phase admise'
            elif not expect_tfix and 'TemporalFix fusionné chargé : réseau' in text:reason='conf sans reçu chargé'
            elif time.monotonic()>=deadline:reason='timeout'
            if reason:break
            time.sleep(.075)
        if reason:
            try:os.killpg(child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                child.wait(timeout=5)
        rc=child.returncode
    (out/(label+'.exit')).write_text(f'{rc}\n')
    if reason:(out/(label+'.refused.txt')).write_text(reason+'\n')
    require(not reason,f'{label}: {reason}')
    return rc,log_path.read_text(errors='strict')


def verify_good(engines,contract):
    rows=snapshot(engines,contract['plans']);require(all(rows[n]==contract['plans'][n] for n in contract['good25']),'25 plans ou sidecars changé')
    half.verify_derived(PRIVATE,contract['full']);full.validate_config(PRIVATE)
    return rows


def build_record(engines,contract):
    path=engines/CONF;digest=sha(path);r=half.plan_receipt(path,digest)
    journal=path.with_name(CONF+'.build.log');inspector=path.with_name(CONF+'.layers.json')
    lines=journal.read_text(errors='strict').splitlines()
    starts=[l for l in lines if l.startswith('&&&& RUNNING TensorRT.trtexec [TensorRT v110500] [b63] # ')]
    ends=[l for l in lines if l.startswith('&&&& PASSED TensorRT.trtexec [TensorRT v110500] [b63] # ')]
    require(len(starts)==len(ends)==1 and lines[-1].startswith('[kirari] trtexec : code 0 '),'journal final incomplet ou retry')
    args=shlex.split(starts[0].split(' # ',1)[1]);end=shlex.split(ends[0].split(' # ',1)[1]);require(args==end,'commande finale différente')
    # Le lien privé est retiré dès la fin de phase02. Ne pas le recréer pour valider après coup :
    # le chemin lexical journalisé doit être exactement celui que run_phase a donné au lecteur,
    # et la cible officielle utilisée par clone/execute reste authentifiée indépendamment.
    official=Path(contract['assets']['trtexec']['path']).resolve(strict=True)
    require(Path(args[0])==PRIVATE/'bin/trtexec' and sha(official)==contract['assets']['trtexec']['sha256'],
            'builder inattendu')
    require('--onnx='+str(PRIVATE/'cache/kirari/modeles'/contract['conf_source']['name']) in args and
            '--skipInference' in args and '--profilingVerbosity=detailed' in args and any(a.startswith('--exportLayerInfo=') for a in args),'recette conf')
    doc=json.loads(inspector.read_text());layers=doc['Layers'];io=doc['I/O Tensors']
    require(layers and io and all(isinstance(x.get('LayerType'),str) and x['LayerType'] for x in layers) and all(x.get('Name') for x in io),'Inspector non valide')
    r.update({'plan':CONF,'previous_sha256':BAD_SHA,'same_bytes_rebuilt':digest==BAD_SHA,'builder_argv':args,
              'builder_lexical_path':args[0],'builder_official_target':str(official),
              'builder_official_sha256':contract['assets']['trtexec']['sha256'],
              'build_log_sha256':sha(journal),'inspector_sha256':sha(inspector),'layers':len(layers),'io':len(io)})
    return r


def validate_full_route(out,label,log,rc):
    require(rc==0,'lecture Strong full exit nonzero')
    app=[x for x in log.splitlines() if 'stabilisation temporelle strong fusionnée :' in x]
    enc=[x for x in log.splitlines() if 'TemporalFix fusionné chargé : réseau' in x]
    require(len(app)==len(enc)==1 and app[0].endswith(f'{full.MODEL} en 1920x1080') and enc[0].endswith('réseau 1920×1080'),'route Strong full non attestée')
    data=tomllib.loads((out/(label+'.toml')).read_text());require(data['engine']=='tensorrt' and data['gpu']==base.GPU and data['work_height']==1080 and data['new_frames']>0 and data['span_variant']=='FP16 native' and data['rife_model']=='rife_v4.25.onnx','chaîne différente')
    require('RIFE fusionné chargé' in log and 'SPAN FP16 natif chargé' in log and 'profil GPU · grade HDR' not in log,'grade/chaîne')
    counter=re.findall(r'stabilisation temporelle : (\d+) passes, (\d+) reflétées à un bord, (\d+) ingestions brutes encodées une fois',log)
    require(len(counter)==1 and int(counter[0][0])>0 and int(counter[0][2])>0,'TFix n’a pas exécuté')
    ev=half.presentation_evidence(str(out/label));require(not ev['validation'] and 219000000<=ev['first_pts_us']<=221000000,'PTS/présentation')
    return {'fresh':data['new_frames'],'presentation':ev,'tf_counters':list(map(int,counter[0]))}


def validated_previous(out):
    """Read only the exact stopped v1 and unchanged clone. No builder, GPU or plan writes."""
    require(out==HERE/'results-v1' and out.is_dir() and not (PRIVATE/'bin/trtexec').exists() and
            not (PRIVATE/'bin/trtexec').is_symlink(),'reprise exacte v1/constructeur absent')
    c=json.loads(PREP.read_text());require(original_identity()==c,'témoin original changé')
    stopped=json.loads((out/'result.json').read_text());ident=json.loads((out/'identity.json').read_text())
    require(stopped['status']=='stopped' and stopped['reason']=='builder inattendu' and stopped['original_unchanged'] and
            stopped['phases']=={'01':{'exit':0,'explicit_rejection':True,'suspect_unchanged':True}},'arrêt v1 différent')
    require(ident['contract_sha256']==sha(PREP) and ident['scratch']==str(PRIVATE),'identité clone')
    for name,leaf in (('app','kirari'),('module','kirari_backend_tensorrt.so')):
        require(sha(Path(ident[name]))==sha(PRIVATE/'bin'/leaf)==ident[name+'_sha256'],f'binaire {name} changé')
    for label,cache_only,builder_present in (('01-cache-only-refusal',True,False),('02-rebuild-conf',False,True)):
        observed=json.loads((out/(label+'.command.json')).read_text())
        require(observed['argv']==command(out,label,c,cache_only) and observed['profile']==str(PRIVATE) and
                observed['cache_only']==cache_only and observed['builder_present']==builder_present and
                int((out/(label+'.exit')).read_text())==0 and not (out/(label+'.refused.txt')).exists(),'phase/commande préexistante différente')
    first=(out/'01-cache-only-refusal.log').read_text();second=(out/'02-rebuild-conf.log').read_text()
    expected_stem=c['conf_source']['name'].removesuffix('.onnx')
    require('constructeur désactivé' in first and 'lecture sans elle' in first and 'construction de aji-v3-' not in first and
            'TemporalFix fusionné chargé : réseau' not in first and any(expected_stem in line and 'FieldMissing' in line for line in first.splitlines()) and
            all(f'moteur en cache {name}' in first for name in c['four_full_roles'].values()),'preuve refus v1')
    require(full.parse_roles(second,c['full'])=={'conf':CONF} and 'nouvel essai sans lui' not in second,'preuve build conf unique')
    engines=PRIVATE/'cache/kirari/engines';after=verify_good(engines,c)
    record=build_record(engines,c)
    require(record['same_bytes_rebuilt'] and '--builderOptimizationLevel=5' in record['builder_argv'] and
            '--tilingOptimizationLevel=3' in record['builder_argv'] and '--device=0' in record['builder_argv'],'recette/plan v1 distinct')
    route=validate_full_route(out,'02-rebuild-conf',second,0)
    return c,engines,{'scope':'CPU validation only of existing v1 stopped on removed ephemeral symlink; no new build',
                      'previous_result_sha256':sha(out/'result.json'),'identity_sha256':sha(out/'identity.json'),
                      'phase01':stopped['phases']['01'],'phase02':{'new_receipt':record,'route':route},
                      'snapshot_after_phase02':after,'original_unchanged':True,'builder_absent':True,
                      'phase01_log_sha256':sha(out/'01-cache-only-refusal.log'),'phase02_log_sha256':sha(out/'02-rebuild-conf.log')}


def validate_resume_cpu(out):
    require(not (out/'phase02-validation-v2.json').exists() and not (out/'03-cache-only-reuse.log').exists(),'validation/reprise déjà réalisée')
    _,engines,proof=validated_previous(out)
    for suffix in ('.sha256','.build.log','.layers.json'):
        target=out/('conf-new'+suffix);require(not target.exists(),'archive existante');shutil.copyfile(engines/(CONF+suffix),target)
        require(sha(target)==proof['snapshot_after_phase02'][CONF]['sidecars'][suffix]['sha256'],'copie reçue différente')
    dump(out/'phase02-validation-v2.json',proof)


def resume_only_warm(out):
    require(not (out/'result-resume-v2.json').exists() and not (out/'03-cache-only-reuse.log').exists(),'reprise déjà tentée')
    c,engines,proof=validated_previous(out)
    require(json.loads((out/'phase02-validation-v2.json').read_text())==proof,'preuve CPU de reprise différente')
    for suffix in ('.sha256','.build.log','.layers.json'):
        require(sha(out/('conf-new'+suffix))==proof['snapshot_after_phase02'][CONF]['sidecars'][suffix]['sha256'],'archive reçue modifiée')
    report={'scope':'resume phase03 only; phases01/02 already valid CPU; no new construction','previous_result_sha256':proof['previous_result_sha256'],
            'phase02_validation_sha256':sha(out/'phase02-validation-v2.json'),'status':'started'}
    try:
        with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(base.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
            for lock in (l1,l2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            smi=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,driver_version','--format=csv,noheader'],text=True,timeout=10).strip()
            require(smi==json.loads((out/'result.json').read_text())['device'],'GPU/pilote différent');report['device']=smi
            rc,log=run_phase(out,'03-cache-only-reuse',c,True,True)
            require('constructeur désactivé' in log and 'construction de aji-v3-' not in log and
                    not (PRIVATE/'bin/trtexec').exists() and not (PRIVATE/'bin/trtexec').is_symlink(),'reprise a reconstruit')
            require(snapshot(engines,c['plans'])==proof['snapshot_after_phase02'],'26 plans/reçus changés')
            report['phase03']={'route':validate_full_route(out,'03-cache-only-reuse',log,rc),'all26_unchanged':True}
        report['status']='completed'
    except (RuntimeError,AssertionError,OSError,ValueError,subprocess.SubprocessError) as exc:report['status']='stopped';report['reason']=str(exc)
    try:report['original_unchanged']=original_identity()==c
    except Exception as exc:report['original_unchanged']=False;report['original_reason']=str(exc)
    dump(out/'result-resume-v2.json',report)
    return 0 if report['status']=='completed' and report['original_unchanged'] else 3


def execute(out,app,module,app_sha,module_sha):
    require(not out.exists() and PREP.exists() and not PRIVATE.exists(),'qualification déjà commencée')
    c=json.loads(PREP.read_text());require(original_identity()==c,'source ou cache original modifié après prévol')
    out.mkdir();dump(out/'identity.json',{'contract_sha256':sha(PREP),'app':str(app),'app_sha256':app_sha,'module':str(module),'module_sha256':module_sha,'scratch':str(PRIVATE),'timing_cache':'cold intentionally; prohibit automatic second attempt'})
    report={'scope':'one private reader qualification, no performance verdict','phases':{},'status':'started'}
    try:
        engines=clone(c,app,module,app_sha,module_sha)
        with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(base.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
            for lock in (l1,l2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            smi=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,driver_version','--format=csv,noheader'],text=True,timeout=10).strip()
            require(smi.startswith(RTX+','),'GPU différent');report['device']=smi
            # 1: exact suspect remains present; cache-only physically lacks trtexec.
            rc,log=run_phase(out,'01-cache-only-refusal',c,True,False)
            require(rc in (0,1) and 'constructeur désactivé' in log and 'plan TensorRT absent ou invalide' in log and
                    'stabilisation temporelle' in log and ('lecture sans elle' in log or 'refusée' in log) and
                    'TemporalFix fusionné chargé : réseau' not in log and 'construction de aji-v3-' not in log,'refus explicite TFix absent')
            expected_stem=c['conf_source']['name'].removesuffix('.onnx')
            require(any(expected_stem in line and 'plan TensorRT absent ou invalide' in line and 'FieldMissing' in line
                        for line in log.splitlines()) and f'moteur en cache {CONF}' not in log,'le refus doit concerner conf lui-même')
            require(all(f'moteur en cache {name}' in log for name in c['four_full_roles'].values()),'un des quatre autres rôles Strong est indisponible')
            if rc==0:
                data=tomllib.loads((out/'01-cache-only-refusal.toml').read_text());require(data['engine']=='tensorrt' and data['new_frames']>0 and data['work_height']==1080 and data['rife_model']=='rife_v4.25.onnx','lecture de repli différente')
            require(verify_good(engines,c)==c['plans'] and not (engines/(CONF+'.sha256')).exists(),'autoattestation ou mutation suspect')
            report['phases']['01']={'exit':rc,'explicit_rejection':True,'suspect_unchanged':True}
            # 2: one cold timing attempt, only this missing-receipt conf may be built.
            builder=PRIVATE/'bin/trtexec';builder.symlink_to(Path(c['assets']['trtexec']['path']).resolve(strict=True))
            try:rc,log=run_phase(out,'02-rebuild-conf',c,False,True)
            finally:builder.unlink()
            roles=full.parse_roles(log,c['full']);require(roles=={'conf':CONF} and 'nouvel essai sans lui' not in log,'plus d’une construction conf')
            row=build_record(engines,c);verify_good(engines,c)
            report['phases']['02']={'route':validate_full_route(out,'02-rebuild-conf',log,rc),'new_receipt':row}
            after=snapshot(engines,c['plans'])
            for suffix in ('.sha256','.build.log','.layers.json'):shutil.copyfile(engines/(CONF+suffix),out/('conf-new'+suffix))
            # 3: physically absent constructor and exactly 26 plans/sidecars preserved.
            rc,log=run_phase(out,'03-cache-only-reuse',c,True,True)
            require('constructeur désactivé' in log and 'construction de aji-v3-' not in log and not (PRIVATE/'bin/trtexec').exists(),'reprise a reconstruit')
            require(snapshot(engines,c['plans'])==after,'reprise modifiée')
            report['phases']['03']={'route':validate_full_route(out,'03-cache-only-reuse',log,rc),'all26_unchanged':True}
        report['status']='completed'
    except (RuntimeError,AssertionError,OSError,ValueError,subprocess.SubprocessError) as exc:report['status']='stopped';report['reason']=str(exc)
    try:report['original_unchanged']=original_identity()==c
    except Exception as exc:report['original_unchanged']=False;report['original_reason']=str(exc)
    dump(out/'result.json',report)
    return 0 if report['status']=='completed' and report['original_unchanged'] else 3


def main():
    p=argparse.ArgumentParser(description=__doc__);m=p.add_mutually_exclusive_group(required=True)
    m.add_argument('--prepare',action='store_true');m.add_argument('--execute-local-authorized',action='store_true')
    m.add_argument('--validate-resume-cpu',action='store_true');m.add_argument('--resume-only-warm',action='store_true')
    for key in ('app','module','out'):p.add_argument('--'+key,type=Path)
    for key in ('app-sha','module-sha'):p.add_argument('--'+key)
    a=p.parse_args()
    if a.prepare:require(not PREP.exists(),'prévol déjà écrit');dump(PREP,original_identity());return 0
    if a.validate_resume_cpu or a.resume_only_warm:
        require(a.out and a.out.resolve()==HERE/'results-v1','répertoire reprise v1 exact')
        if a.validate_resume_cpu:validate_resume_cpu(a.out.resolve());return 0
        return resume_only_warm(a.out.resolve())
    require(a.app and a.module and a.out and a.app_sha and a.module_sha and a.out.resolve().parent==HERE,'paramètres matériels/chemin')
    return execute(a.out.resolve(),a.app.resolve(),a.module.resolve(),a.app_sha,a.module_sha)


if __name__=='__main__':sys.exit(main())
