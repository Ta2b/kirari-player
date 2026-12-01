#!/usr/bin/env python3
"""Four guarded reader cells per model, same public SPAN & S1 plans/PTS.

Functional diagnostic only; no timing claim, no GPU without explicit flag.
Mixed plans are exclusively the freshly qualified combined-stage artifacts.
"""
import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib

HERE = Path(__file__).resolve().parent
TF = HERE.parent / 'slang-cubecl/tfix-glue'
CAT = TF / 'backend-public-catalog-v1'
sys.path.insert(0,str(TF/'backend-private-corrected-v1'))
import qualify_reader as q
import qualify_combined_reader as c
spec = importlib.util.spec_from_file_location('combined_stage', HERE/'qualify.py')
z = importlib.util.module_from_spec(spec); spec.loader.exec_module(z)

SCHEDULE = ('stock-off','stock-on','mixed-on','mixed-off')
STOCK = {
    '425-1080': ('rife_v4.25-2f211e4460a13e57.ajpvk','afbb1d3eacac909a509c7042fd1fb3f718a273fba8ff0b7d6e56ad8f9d45af02'),
    '422lite-1080': ('rife_v4.22_lite-58d9e0b2a0afd62d.ajpvk','b231e6178f6fc6b120c8cc63bfb72e4992110ed7f9b8cc171c6d5487465b35e5')}
SPAN = ('2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16-b29b2451673ccf33.ajpvk','9964f00d2d35acd6284e26fde171280d9b036911597754f3628ad3dbd6718574')
MARK='RIFE_VK_MIXED_WIDE_PRIVATE_V1'


def entry(path,digest):
    p=Path(path); z.need(z.sha(p)==digest,'seed SHA '+str(p))
    return {'path':str(p),'sha256':digest,'bytes':p.stat().st_size}


def previous_refusal():
    # Confirm that the old reader selected a different output mathematical
    # contract; none of the six pieces/shape/reductions changed.
    old=HERE/'reader-425-1080-v1';summary=z.read(old/'summary.json')
    z.need(not summary['complete'] and set(summary['results'])=={'stock-off','stock-on'},'ancien refus non exact')
    log=old/'mixed-on.log';z.need('prototype RIFE wide : modele/forme/grille hors contrat' in log.read_text(),'refus manifeste absent')
    models=z.DEST/'readers/425-1080/mixed-on/profil/.cache/kirari/modeles'
    image,=models.glob('*-image.rifefused');cubic,=models.glob('*-image-cubic.rifefused')
    a,b=image.read_text(),cubic.read_text();z.need(a.replace('output image\n','output image-cubic\n')==b,'diff manifeste autre que warp')
    old_cfg=tomllib.loads((old/'mixed-on.play.toml').read_text());z.need('cubic_warp' not in old_cfg['interpolation'],'ancienne recette explicite')
    return {'summary_sha256':z.sha(old/'summary.json'),'refusal_log_sha256':z.sha(log),'image_manifest_sha256':z.sha(image),
            'image_cubic_manifest_sha256':z.sha(cubic),'sole_difference':'output image -> output image-cubic',
            'source':'PlaySettings::cubic_warp default true; rife_fused_output(false,true) chooses ImageCubic; private wide only accepts Image','scope':'different warp contract, not numerical or module failure'}


def preflight(case, stage_required, bilinear_v2=False):
    comp, _=z.identity(); stage=z.read(z.PRE); row=stage['contracts'][case]
    assets=Path(comp['reader']).parent
    original=z.read(CAT/'preflight-reader.json'); public=z.read(TF/'backend-private-levels-v1/public-libs-stage-receipt.json')
    for name,e in public['public_assets'].items():
        if name.startswith(('lib/','models/','fonts/','luts/')):entry(assets/name,e['sha256'])
    z.need(z.sha(q.SOURCE)==c.SOURCE_SHA==original['source_sha256'],'source PTS')
    model=assets/'models/rife'/(row['model']+'.onnx'); entry(model,row['whole']['sha256'])
    span=assets/original['models']['--model=']['relative'];entry(span,original['models']['--model=']['sha256'])
    entry(assets/'models/temporalfix/temporalfix_s1_v1.1_op18_fp16.onnx',q.MODEL_SHA)
    pub=Path(original['seed_plans']['vulkan/'+SPAN[0]]['path']).parent
    lite=z.read(z.UP/'rc11-public-vulkan-rife-lite-v1/receipt.json')
    public_cache=pub if case=='425-1080' else Path(lite['profile'])/'cache/kirari/engines/vulkan'
    stock={p[0]:entry(public_cache/p[0],p[1]) for p in (SPAN,STOCK[case])}
    proof=z.read(CAT/'gpu-reader-v1/result.json'); qual=z.read(CAT/'gpu-s1-v1/summary.json')
    z.need(proof['complete'] and qual['complete'] and all(x['outputs']['rgb']['pass'] for x in qual['phases'].values()),'S1 private4 précédent non qualifié')
    prior=Path(z.read(CAT/'gpu-reader-v1/scratch.json')['path'])/'profil/.cache/kirari'
    tfix={Path(n).name:entry(prior/'engines'/n,e['sha256']) for n,e in proof['results']['on-s1-warm']['plans'].items() if 'private4-public-stock-tuned' in n}
    z.need(len(tfix)==5,'TFix S1 exact 5 plans')
    # Cold-derived recipe output from same version; copy only small matching model files, never old RIFE runtime cache.
    tfix_pre=z.read(CAT/'preflight-s1.json')
    tfix_models={Path(p['path']).name:entry(prior/'modeles'/Path(p['path']).name,p['sha256']) for p in tfix_pre['pieces']+tfix_pre['manifests']}
    z.need(len(tfix_models)==7 and tfix_pre['source_sha256']==q.MODEL_SHA,'dérivés TFix exacts')
    cache_compile={n:entry(i['path'],i['sha256']) for n,i in original['compilation_cache'].items()}
    mixed=None; mixed_autotune=None; stage_receipts={}
    stock_autotune=entry(public_cache/'autotune.tsv',z.sha(public_cache/'autotune.tsv')) if (public_cache/'autotune.tsv').is_file() else None
    if stage_required:
        for scene in z.SCENES:
            path=HERE/(case+'-'+scene+'.json'); r=z.read(path)
            z.need(r['status']=='completed' and r['admitted_55db'] and r['crop_ring_byte_exact'],'stage mixed non vert')
            stage_receipts[scene]=z.sha(path)
        cache=z.DEST/case/'cache/vulkan'; current=z.inventory(cache)
        z.need(current==r['cache_after'],'cache combined stage changé')
        mixed={SPAN[0]:stock[SPAN[0]],**{n:entry(cache/n,i['sha256']) for n,i in current.items() if n.endswith('.ajpvk')}}
        z.need(len(mixed)==len(row['pieces'])+1,'plans mixed exacts')
        if 'autotune.tsv' in current:mixed_autotune=entry(cache/'autotune.tsv',current['autotune.tsv']['sha256'])
    derived={}
    for p in row['pieces']:
        for file,digest in ((p['source_name'],p['source_sha256']),(p['run_name'],p['run_sha256'])):derived[file]=entry(z.MODELS/file,digest)
    m=row['image_manifest'];derived[m['name']]=entry(z.MODELS/m['name'],m['sha256'])
    return {'case':case,'reader':comp['reader'],'reader_sha256':comp['reader_sha256'],'module_sha256':comp['module_sha256'],
            'span_model':str(span),'rife_model':str(model),'rife_name':row['model'],'public_lib':str(assets/'lib'),
            'source':str(q.SOURCE),'source_sha256':c.SOURCE_SHA,'stock':stock,'mixed':mixed,'tfix':tfix,'tfix_models':tfix_models,
            'rife_derived_models':derived,'compilation_cache':cache_compile,'stage_receipts':stage_receipts,'guards':c.GUARDS,
            'stock_autotune':stock_autotune,'mixed_autotune':mixed_autotune,
            'schedule':list(SCHEDULE),'cap_s':90,'pts_start_s':220,'seconds':6,'cubic_warp':False if bilinear_v2 else None,
            'previous_refusal':previous_refusal() if bilinear_v2 else None,
            'scope':'functional; same bilinear image mode, SPAN stock, grade OFF, S1 OFF/ON; no promotion/timing claim' if bilinear_v2 else 'historical recipe without explicit warp (not comparable)'}


def validate(out,label,contract):
    log=(out/f'{label}.log').read_text(errors='strict'); enabled=label.endswith('-on');mixed=label.startswith('mixed')
    ev=c.presentation_evidence(str(out/label));g=c.GUARDS
    z.need(not ev['validation'] and ev['coverage']>=g['min_feedback'] and ev['first_pts_us']==g['first_pts_us'] and ev['media_span_us']>=g['min_media_span_us'] and ev['last_pts_us']<=g['max_last_pts_us'],'PTS/présentation')
    # Real app reports the fused route with its explicit " fused" suffix.
    # Require it for mixed; do not broaden the stock grammar or fallback guard.
    route=c.ROUTE.replace('rife_v4.25',contract['rife_name']+(' fused' if mixed else ''))
    z.need('backend Vulkan : NVIDIA GeForce RTX 4070 Ti' in log and route in log and 'SDR output' in log,'route/SDR')
    z.need(not any(s in log for s in (q.MARK,q.REOPEN,q.SKIP,'SPAN refusé après la préparation','lecture sans elle','RIFE à la place','repli Vulkan','RIFE fusionné indisponible','construit en ','artefact réécrit','profil GPU · grade HDR','TensorRT 11.5 : bibliothèque chargée','pré-analyse des plans :')),'refus/repli/rebuild/grade')
    if mixed:
        z.need(MARK in log and 'RIFE fusionné : six moteurs et noyaux de colle, image' in log and 'moteur RIFE fusionné 1920×1088' in log,'route wide image non attestée')
        n=5 if contract['case']=='425-1080' else 4
        z.need(f'RIFE fusionné chargé : 1920×1088, {n} blocs, sortie image [{MARK}]' in log,'nombre blocs exact')
    else:
        z.need(MARK not in log and 'RIFE fusionné non utilisé : ce moteur ne le fait pas' in log and 'moteur RIFE '+STOCK[contract['case']][0] in log,'route whole stock non attestée')
    motion=re.findall(r'RIFE ×2 : (\d+) paires, (\d+) interpolées',log);span=re.findall(r'profil GPU : moteur 3×1080×1920 · (\d+) mesures',log)
    present=re.findall(r'présentation : niveau wayland, (\d+) présentées, (\d+) revenues \((\d+) écartées\), (\d+) perdues',log)
    z.need(len(motion)==1 and int(motion[0][1])>=g['min_motion_passes'] and len(span)==1 and int(span[0])>0 and len(present)==1 and int(present[0][3])<=g['max_display_lost'],'compteurs RIFE/SPAN/présentation')
    tfix=re.findall(r'stabilisation temporelle : (\d+) passes, (\d+) reflétées à un bord, (\d+) ingestions brutes encodées une fois',log)
    if enabled:z.need(c.T_FIX in log and len(tfix)==1 and int(tfix[0][0])>=g['min_tfix_passes'] and int(tfix[0][2])>=int(tfix[0][0]),'TFix ON non exécuté')
    else:z.need(c.T_FIX not in log and not tfix,'TFix OFF non respecté')
    cadence=re.findall(r'pertes de l.affichage (\d+).*?pertes du GPU (\d+)',log);z.need(len(cadence)==1,'cadence absente')
    return {'presentation':ev,'motion_counts':list(map(int,motion[0])),'span_count':int(span[0]),
            'tfix_counts':list(map(int,tfix[0])) if tfix else None,'cadence_losses':list(map(int,cadence[0])),
            'stage_logs':re.findall(r'profil GPU : ([^\n]+)',log)}


def play_bounded_v2(argv,log,env,scratch,cap):
    # Same watchdog and scratch limit as private4 harness, plus immediate
    # refusal if the requested route falls back during startup (no build).
    watch=Path(env['XDG_CACHE_HOME'])/'kirari/present-stall.txt';original=c.generation(watch);deadline=time.monotonic()+cap
    forbidden=('RIFE fusionné indisponible','lecture sans elle','TFix Vulkan refusé','RIFE à la place','SPAN refusé après la préparation','repli Vulkan','construit en ','artefact réécrit')
    with log.open('xb') as f,subprocess.Popen(argv,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True) as proc:
        try:
            while True:
                c.scratch_bound(scratch);z.need(time.monotonic()<deadline,f'délai {cap}s dépassé')
                now=c.generation(watch);z.need(now is None or now==original,'blocage présentation signalé')
                text=log.read_text(errors='replace');bad=next((x for x in forbidden if x in text),None)
                z.need(bad is None,'refus/reconstruction détecté pendant lecture : '+str(bad))
                try:code=proc.wait(timeout=min(.25,max(.01,deadline-time.monotonic())))
                except subprocess.TimeoutExpired:continue
                z.need(code==0,f'lecteur exit {code}');break
        finally:
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                proc.wait()


def make_settings(folder,enabled):
    c.settings(folder,enabled)
    text=(folder/'play.toml').read_text();z.need('rife_fused =' not in text and 'cubic_warp =' not in text,'réglage RIFE ambigu')
    text=text.replace('[interpolation]\n','[interpolation]\nrife_fused = true\ncubic_warp = false\n')
    (folder/'play.toml').write_text(text);cfg=tomllib.loads(text)
    z.need(cfg['interpolation']['rife_fused'] and cfg['interpolation']['cubic_warp'] is False and not cfg['engines']['fast_precision'],'rife strict bilinéaire')
    return text


def revalidate_mixed_on(case,contract):
    z.need(case=='425-1080' and contract['cubic_warp'] is False,'only exact stopped 425 cell')
    out=HERE/('reader-'+case+'-bilinear-v2'); original=z.read(out/'summary.json');prior=z.read(out/'contract.json')
    z.need(original['reason']=='route/SDR' and not original['complete'] and set(original['results'])=={'stock-off','stock-on'},'only original parser stop')
    z.need(prior==contract,'reader contract changed')
    label='mixed-on';log=out/f'{label}.log';text=log.read_text()
    z.need(c.ROUTE not in text and c.ROUTE.replace('rife_v4.25','rife_v4.25 fused') in text and 'SDR output' in text,'not isolated suffix mismatch')
    command=z.read(out/f'{label}.command.json');cache_out=z.read(out/f'{label}.cache.json')
    z.need(command['mixed'] and command['tfix'] and command['argv'][0]==contract['reader'] and '--rife-image' in command['argv'],'command identity')
    cell=z.DEST/'readers-bilinear-v2'/case/label;cache=cell/'profil/.cache/kirari/engines';modeles=cache.parent/'modeles'
    z.need(command['plans_before']==cache_out['plans']==q.plans(cache) and command['inventory_before']==cache_out['inventory']==z.inventory(cache/'vulkan'),'cache not exact unchanged')
    for k in ('rife_derived_models','tfix_models'):
        for n,i in contract[k].items():z.need(z.sha(modeles/n)==i['sha256'],'derived SHA')
    cfg=tomllib.loads((out/f'{label}.play.toml').read_text());z.need(cfg['interpolation']['cubic_warp'] is False and cfg['image']['temporal_fix']=='light' and not cfg['grade']['enabled'],'config')
    row=validate(out,label,contract);row['plans']=cache_out['plans'];row['scratch_bytes']=c.scratch_bound(cell)
    receipt={'gpu':False,'scope':'existing mixed-on capture, exact fused suffix only corrected; no rerun','original_summary_sha256':z.sha(out/'summary.json'),
             'capture_sha256':{p.name:z.sha(p) for p in out.glob('mixed-on.*') if p.is_file()},'row':row,'remaining':['mixed-off']}
    z.dump(out/'mixed-on.cpu-validated-v2.json',receipt)
    print('CPU existing mixed-on PASS',row['presentation']['fresh'],'fresh')
    return receipt


def run(case,contract,continuation=False):
    # Isolated cache per cell, same immutable input plans. No builds in the reader.
    z.need(contract['cubic_warp'] is False,'bilinear v2 contract mandatory')
    labels=SCHEDULE;out=HERE/('reader-'+case+'-bilinear-v2'); scratch=z.DEST/'readers-bilinear-v2'/case
    if continuation:
        proof_path=out/'mixed-on.cpu-validated-v2.json';proof=z.read(proof_path)
        z.need(case=='425-1080' and proof['remaining']==['mixed-off'] and proof['original_summary_sha256']==z.sha(out/'summary.json'),'continuation non autorisée')
        z.need(not (out/'mixed-off.log').exists() and all(z.sha(out/n)==h for n,h in proof['capture_sha256'].items()),'captures précédentes changées')
        contract=dict(contract,prior_cpu_validation_sha256=z.sha(proof_path),schedule=['mixed-off'],scope=contract['scope']+'; continuation non contiguous, no reroll')
        labels=('mixed-off',);out=HERE/('reader-'+case+'-bilinear-v2-mixed-off-continuation');scratch=z.DEST/'readers-bilinear-v2-mixed-off-continuation'/case
    z.need(not out.exists() and not scratch.exists() and shutil.disk_usage(z.UP).free>2*1024**3,'reader output/quota')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(z.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();scratch.mkdir(parents=True);z.dump(out/'contract.json',contract);q.graphics_preflight(out);q.snapshot(out/'gpu-before.csv')
        result={}
        try:
            for label in labels:
                enabled=label.endswith('-on');mixed=label.startswith('mixed')
                cell=scratch/label;cell.mkdir();env=q.player_environment(cell)
                cache=Path(env['XDG_CACHE_HOME'])/'kirari/engines';modeles=cache.parent/'modeles';modeles.mkdir(parents=True);(cache/'vulkan').mkdir(parents=True)
                plans=dict(contract['mixed'] if mixed else contract['stock'])
                if enabled:plans.update(contract['tfix'])
                for n,i in plans.items():z.copy_checked(i['path'],cache/'vulkan'/n,i['sha256'])
                tune=contract['mixed_autotune' if mixed else 'stock_autotune']
                if tune:z.copy_checked(tune['path'],cache/'vulkan/autotune.tsv',tune['sha256'])
                for n,i in (contract['rife_derived_models'] if mixed else {}).items():z.copy_checked(i['path'],modeles/n,i['sha256'])
                for n,i in (contract['tfix_models'] if enabled else {}).items():z.copy_checked(i['path'],modeles/n,i['sha256'])
                for n,i in contract['compilation_cache'].items():
                    p=Path(env['XDG_CACHE_HOME'])/n;p.parent.mkdir(parents=True,exist_ok=True);z.copy_checked(i['path'],p,i['sha256'])
                folder=cell/'settings';text=make_settings(folder,enabled)
                env={k:v for k,v in env.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT','LD_LIBRARY_PATH')}
                if mixed:env['KIRARI_AB_RIFE_VK_GRID_WIDE_PRIVATE']='1'
                if enabled:env['KIRARI_AB_TFIX_VK_PRIVATE']='1'
                env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',LD_LIBRARY_PATH=contract['public_lib'],SDL_VIDEODRIVER='wayland')
                argv=[contract['reader'],'play',contract['source'],'--debug','--mute','--no-resume','--present=wayland','--window=1280x720','--seconds=6','--start=220','--work-height=1080','--sdr','--motion=rife','--no-span-native','--no-scene-map','--no-shot-cuts','--rife=2','--rife-image','--model='+contract['span_model'],'--rife-model='+contract['rife_model'],f'--data-dir={folder}',f'--stats={out/label}.tsv']
                expected={'vulkan/'+n:{k:i[k] for k in ('sha256','bytes')} for n,i in plans.items()};before=q.plans(cache);z.need(before==expected,'cache pré-cellule exact')
                before_inventory=z.inventory(cache/'vulkan')
                z.dump(out/f'{label}.command.json',{'argv':argv,'mixed':mixed,'tfix':enabled,'plans_before':before,'inventory_before':before_inventory});(out/f'{label}.play.toml').write_text(text)
                play_bounded_v2(argv,out/f'{label}.log',env,cell,contract['cap_s']);after=q.plans(cache)
                after_inventory=z.inventory(cache/'vulkan');z.dump(out/f'{label}.cache.json',{'plans':after,'inventory':after_inventory});z.need(after==expected and after_inventory==before_inventory,'plans ou autotune warm changés')
                for n,i in (contract['rife_derived_models'] if mixed else {}).items():z.need(z.sha(modeles/n)==i['sha256'],'dérivé RIFE modifié')
                for n,i in (contract['tfix_models'] if enabled else {}).items():z.need(z.sha(modeles/n)==i['sha256'],'dérivé TFix modifié')
                row=validate(out,label,contract);row['plans']=after;row['scratch_bytes']=c.scratch_bound(cell);z.dump(out/f'{label}.result.json',row);result[label]=row
                print(label,row['presentation']['fresh'],'fraîches',flush=True)
            z.dump(out/'summary.json',{'complete':True,'scope':contract['scope'],'results':result})
        except Exception as err:
            z.dump(out/'summary.json',{'complete':False,'reason':str(err),'results':result});raise
        finally:q.snapshot(out/'gpu-after.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=z.CASES,required=True);p.add_argument('--local-authorized',action='store_true');p.add_argument('--require-stage',action='store_true');p.add_argument('--strict-v2',action='store_true');p.add_argument('--bilinear-v2',action='store_true');p.add_argument('--revalidate-captured-mixed-on',action='store_true');p.add_argument('--resume-missing-mixed-off',action='store_true');a=p.parse_args()
    if a.strict_v2:
        spec=importlib.util.spec_from_file_location('combined_stage_v2',HERE/'qualify_v2.py');v2=importlib.util.module_from_spec(spec);spec.loader.exec_module(v2);z=v2.activate();HERE=v2.R2
    else:z.need(not a.local_authorized,'v1 stage stopped; strict-v2 only')
    z.need(not a.local_authorized or a.bilinear_v2,'reader v1 refused cubic; no reroll, bilinear contract required')
    z.need(not a.revalidate_captured_mixed_on or not a.local_authorized,'CPU revalidate only')
    z.need(not a.resume_missing_mixed_off or a.local_authorized,'continuation requires GPU reservation')
    con=preflight(a.case,a.local_authorized or a.require_stage or a.revalidate_captured_mixed_on,a.bilinear_v2)
    if a.revalidate_captured_mixed_on:revalidate_mixed_on(a.case,con)
    elif a.local_authorized:run(a.case,con,a.resume_missing_mixed_off)
    else:
        target=HERE/('reader-'+a.case+('-ready' if a.require_stage else '-static')+('-bilinear-v2.json' if a.bilinear_v2 else '-v1.json'))
        if a.bilinear_v2:
            settings_root=HERE/('reader-'+a.case+'-bilinear-settings-proof');settings_root.mkdir()
            con['settings_sha256']={}
            for label in SCHEDULE:
                folder=settings_root/label;make_settings(folder,label.endswith('-on'));con['settings_sha256'][label]=z.sha(folder/'play.toml')
        z.dump(target,con);print('CPU reader preflight PASS',a.case,'stage ready' if a.require_stage else 'stage still required')
