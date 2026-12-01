#!/usr/bin/env python3
"""One actual private public-catalogue reader: RIFE dual image x2 + TFix conf ON; SPAN OFF."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import prepare as p
import reader_prepare as b
import reader_run as rr
from reader_run import common, presentation_evidence

HERE=p.HERE/'combined-image-reader';REC=HERE/'prepare.json';OUT=HERE/'one';DEST=p.UP/'portable-combined-dual-conf-image-reader-v1';CAP=100*1024**2
COMB=p.HERE/'combined-dual/build.json';PARENT=p.HERE.parent/'combined-private-wide-tfix-v1/build-receipt.json';Q=p.HERE.parent/'combined-private-qualification/strict-v2';OLD=Q/'reader-425-1080-bilinear-v2';READY=Q/'reader-425-1080-ready-bilinear-v2.json';VALID=OLD/'mixed-on.cpu-validated-v2.json'
LOCAL_DUAL=p.HERE.parent/'rife-fused-diagnostic/wide-private/dual-switch-qualification/quality-v1.json'
MARK='RIFE fusionné chargé : 1920×1088, 5 blocs, sortie image [RIFE_VK_MIXED_DUAL_PRIVATE_V1]'
FPS=2*24000/1001


def prepare_new():
    assert not HERE.exists() and not DEST.exists() and shutil.disk_usage(p.UP).free>CAP+128*1024**2
    c=json.loads(COMB.read_text());parent=json.loads(PARENT.read_text());old=json.loads(READY.read_text());oldrow=json.loads(VALID.read_text())['row'];oldcommand=json.loads((OLD/'mixed-on.command.json').read_text());dual=json.loads(LOCAL_DUAL.read_text());conf=json.loads((p.HERE/'abba/summary.json').read_text())
    assert not c['gpu_accessed'] and c['parent_receipt_sha256']==p.sha(PARENT) and c['reader_sha256']==parent['reader_sha256']==old['reader_sha256'];assert p.sha(c['reader'])==c['reader_sha256'] and p.sha(c['module'])==c['module_sha256']
    assert dual['status']=='completed' and dual['historical_raw_exact'] and dual['all_generations'] and len(dual['epochs'])==8 and conf['completed']
    stage={}
    for scene,attested in old['stage_receipts'].items():
        path=Q/f'425-1080-{scene}.json';row=json.loads(path.read_text());assert p.sha(path)==attested and row['status']=='completed' and row['admitted_55db'] and row['crop_ring_byte_exact'];stage[str(path)]=attested
    assert set(stage) and old['case']=='425-1080' and not old['cubic_warp'] and oldrow['presentation']['coverage']>=old['guards']['min_feedback']
    src=Path(old['source']);ss=src.stat();assert p.sha(src)==old['source_sha256'];meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=avg_frame_rate,r_frame_rate,width,height','-of','json',src],text=True,timeout=30))['streams'];assert meta==[{'width':1920,'height':1080,'r_frame_rate':'24000/1001','avg_frame_rate':'24000/1001'}]
    profile=Path(next(x.split('=',1)[1] for x in oldcommand['argv'] if x.startswith('--data-dir='))).parent;prior_root=profile/'profil/.cache/kirari';prior_cache=prior_root/'engines/vulkan';before=oldcommand['inventory_before'];assert b.inventory(prior_cache)==before
    tfix=old['tfix'];image={k:v for k,v in old['mixed'].items() if k.startswith('rife_v4.25')};assert len(tfix)==5 and len(image)==6 and any('bloc2-' in n and '.fp32-' not in n for n in image) and not any('bloc2.fp32' in n for n in image)
    seeds={**tfix,**image};assert all(before[n]['sha256']==v['sha256']==oldrow['plans']['vulkan/'+n]['sha256'] for n,v in seeds.items())
    derived={**old['tfix_models'],**old['rife_derived_models']};assert len(derived)==17;assert all(p.sha(prior_root/'modeles'/n)==v['sha256'] for n,v in derived.items())
    tfix_source=Path(c['reader']).parent/'models/temporalfix/temporalfix_s1_v1.1_op18_fp16.onnx';native=json.loads(b.REC.read_text());assert p.sha(tfix_source)==native['tfix_source']['sha256'];assert p.sha(old['rife_model'])==native['model_paths']['--rife-model=']['sha256']
    HERE.mkdir();cache_root=DEST/'profil/.cache/kirari';cache=cache_root/'engines/vulkan';models=cache_root/'modeles';cache.mkdir(parents=True);models.mkdir()
    # Do NOT seed SPAN: any accidental SPAN use must fail or be evidenced as a cache mutation.
    for n,v in seeds.items():shutil.copy2(prior_cache/n,cache/n);assert p.sha(cache/n)==v['sha256']
    for n,v in derived.items():shutil.copy2(prior_root/'modeles'/n,models/n);assert p.sha(models/n)==v['sha256']
    compilation={}
    for f in (prior_cache/'autotune.tsv',*prior_cache.glob('pipelines-*.bin')):
        shutil.copy2(f,cache/f.name);h=p.sha(f);assert p.sha(cache/f.name)==h;compilation[f.name]=h
    cfg=DEST/'settings';cfg.mkdir();text=(OLD/'mixed-on.play.toml').read_text();assert 'cubic_warp = false' in text and 'temporal_fix = "light"' in text and 'fast_precision = false' in text
    text=p.replace(text,'upscale = true','upscale = false');inst=next(x for x in text.splitlines() if x.startswith('install_dir = '));text=p.replace(text,inst,f'install_dir = "{cfg/"moteurs"}"');(cfg/'play.toml').write_text(text)
    argv=[x for x in oldcommand['argv'][1:] if not any(x.startswith(k) for k in ('--model=','--data-dir=','--stats='))];assert '--rife=2' in argv and '--rife-image' in argv;argv.append('--no-upscale')
    limits=dict(old['guards']);limits.update(real_time_goal_fps=FPS,min_visible_fps=FPS*.95,max_missing=14,min_tfix_passes=130,cadence_scope='strict 95% of source×2 (fresh confirmed); intentional repeats logged separately, no lowered guard after capture')
    rec={'scope':'native1080p RIFE4.25 dual IMAGE bilinear x2 + TFix light conf two-phase ON, SPAN OFF; one true reader, no motion route or 4K claim. Numerical prerequisites from qualified constituent modules, not newly measured combined outputs. Strict performance target separately from route/PTS/cache.','gpu_accessed':False,'combined_build_sha256':p.sha(COMB),'parent_reader_ready_sha256':p.sha(READY),'parent_mixed_on_validation_sha256':p.sha(VALID),'public_stage_receipts':stage,'local_dual_quality_sha256':p.sha(LOCAL_DUAL),'conf_quality_perf_sha256':p.sha(p.HERE/'abba/summary.json'),'app':c['reader'],'app_sha256':c['reader_sha256'],'module':c['module'],'module_sha256':c['module_sha256'],'source':{'path':str(src),'sha256':old['source_sha256'],'bytes':ss.st_size,'inode':ss.st_ino,'mtime_ns':ss.st_mtime_ns,'frame_rate':meta[0]['avg_frame_rate']},'models':{'rife':{'path':old['rife_model'],'sha256':p.sha(old['rife_model'])},'tfix':{'path':str(tfix_source),'sha256':p.sha(tfix_source)}},'cache':str(cache),'cache_initial':b.inventory(cache),'modeles':str(models),'derived_sha256':{n:v['sha256'] for n,v in derived.items()},'compilation_cache':compilation,'settings':str(cfg),'settings_sha256':p.sha(cfg/'play.toml'),'argv_template':argv,'public_lib':str(Path(c['reader']).parent/'lib'),'guards':limits,'cap_bytes':CAP}
    rec['scratch_initial_bytes']=sum(x.stat().st_size for x in DEST.rglob('*') if x.is_file() and not x.is_symlink());assert rec['scratch_initial_bytes']<CAP-16*1024**2;REC.write_text(json.dumps(rec,indent=2)+'\n')


def preflight():
    assert not OUT.exists();r=json.loads(REC.read_text());common.check(p.sha(COMB)==r['combined_build_sha256'] and p.sha(READY)==r['parent_reader_ready_sha256'] and p.sha(VALID)==r['parent_mixed_on_validation_sha256'] and p.sha(LOCAL_DUAL)==r['local_dual_quality_sha256'] and p.sha(p.HERE/'abba/summary.json')==r['conf_quality_perf_sha256'] and all(p.sha(f)==h for f,h in r['public_stage_receipts'].items()),'reçus historiques modifiés')
    ss=Path(r['source']['path']).stat();common.check((ss.st_size,ss.st_ino,ss.st_mtime_ns)==(r['source']['bytes'],r['source']['inode'],r['source']['mtime_ns']),'vidéo a changé depuis SHA')
    common.check(p.sha(r['app'])==r['app_sha256'] and p.sha(r['module'])==r['module_sha256'],'app/module différent');common.check(all(p.sha(v['path'])==v['sha256'] for v in r['models'].values()),'model source changed')
    common.check(b.inventory(Path(r['cache']))==r['cache_initial'] and len([n for n in r['cache_initial'] if n.endswith('.ajpvk')])==11 and not any(n.startswith('2x_Anime') for n in r['cache_initial']),'cache public changé/contaminé')
    common.check(all(p.sha(Path(r['modeles'])/n)==h for n,h in r['derived_sha256'].items()) and p.sha(Path(r['settings'])/'play.toml')==r['settings_sha256'],'dérivés/settings changés')
    common.check(all(p.sha(Path(r['cache'])/n)==h for n,h in r['compilation_cache'].items()),'cache compilation changé avant test')
    return r


def run(r):
    env=common.player_environment(DEST);env={k:x for k,x in env.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT','LD_LIBRARY_PATH')}
    env.update(KIRARI_AB_TFIX_VK_PRIVATE='1',KIRARI_AB_RIFE_VK_GRID_DUAL_PRIVATE='1',VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',LD_LIBRARY_PATH=r['public_lib'],SDL_VIDEODRIVER='wayland')
    argv=[r['app'],*r['argv_template'],f"--data-dir={r['settings']}",f'--stats={OUT/"frames.tsv"}'];common.dump(OUT/'command.json',{'argv':argv,'timeout_s':180,'env':{k:env.get(k) for k in ('KIRARI_AB_TFIX_VK_PRIVATE','KIRARI_AB_RIFE_VK_GRID_DUAL_PRIVATE','XDG_CACHE_HOME','LD_LIBRARY_PATH','VK_ICD_FILENAMES')}})
    common.graphics_preflight(OUT);common.snapshot(OUT/'gpu-before.csv');result={'completed':False,'functional':False,'real_time_95pct':False,'scope':r['scope'],'prepare_sha256':p.sha(REC)}
    try:
        log=OUT/'reader.log';common.player_run(argv,log,180,env);text=log.read_text(errors='strict');ev=presentation_evidence(str(OUT/'frames'));g=r['guards'];result['presentation']=ev
        common.check(not ev['validation'] and ev['coverage']>=g['min_feedback'] and ev['first_pts_us']==g['first_pts_us'] and ev['media_span_us']>=g['min_media_span_us'] and ev['last_pts_us']<=g['max_last_pts_us'],'PTS/présentation insuffisants')
        common.check('backend Vulkan : NVIDIA GeForce RTX 4070 Ti' in text and rr.TFIX in text and MARK in text and 'RIFE ×2 · rife_v4.25 fused' in text and 'SDR output' in text and all(x not in text for x in ('profil GPU · grade HDR','TensorRT 11.5 : bibliothèque chargée','TFIX_VK_PRIVATE_INJECTION','TemporalFix Vulkan privé refusé','lecture sans elle','repli Vulkan','construit en ','artefact réécrit','profil GPU : rôle agrandissement',' RIFE à la place','SPAN ×2 ·','RIFE_VK_MIXED_WIDE_PRIVATE_V1','sortie motion [RIFE_VK_MIXED_DUAL_PRIVATE_V1]')),'route/refus/repli inattendu')
        after=b.inventory(Path(r['cache']));common.dump(OUT/'cache-after.json',after);common.check(after==r['cache_initial'],'plans/autotune warm modifiés');common.check(all(p.sha(Path(r['modeles'])/n)==h for n,h in r['derived_sha256'].items()),'dérivés warm modifiés')
        present=re.findall(r'présentation : niveau wayland, (\d+) présentées, (\d+) revenues \((\d+) écartées\), (\d+) perdues',text);tfix=re.findall(r'stabilisation temporelle : (\d+) passes, (\d+) reflétées à un bord, (\d+) ingestions brutes encodées une fois',text);motion=re.findall(r'RIFE ×2 : (\d+) paires, (\d+) interpolées, (\d+) coupes de scène, (\d+) dessins tenus',text)
        common.check(len(present)==len(tfix)==len(motion)==1 and int(present[0][3])<=g['max_display_lost'] and int(tfix[0][0])>=g['min_tfix_passes'] and int(tfix[0][2])>=int(tfix[0][0]) and int(motion[0][1])>=g['min_motion_passes'],'compteurs réels TFix/RIFE/presentation')
        result.update(functional=True,tfix_counts=list(map(int,tfix[0])),motion_counts=list(map(int,motion[0])),cache_unchanged=True,stage_logs=re.findall(r'profil GPU : ([^\n]+)',text));size=sum(x.stat().st_size for x in DEST.rglob('*') if x.is_file() and not x.is_symlink());result['scratch_bytes']=size;common.check(size<CAP,'scratch cap dépassé')
        common.check(ev['visible_fps']>=g['min_visible_fps'] and ev['missing']<=g['max_missing'] and ev['dropped']==0,'cadence native ×2 non tenue à 95%');result.update(completed=True,real_time_95pct=True)
    except Exception as e:result['reason']=str(e)
    finally:common.snapshot(OUT/'gpu-after.csv');common.dump(OUT/'result.json',result)
    print(json.dumps({k:result.get(k) for k in ('completed','functional','real_time_95pct','reason','motion_counts','tfix_counts')}|{'visible_fps':result.get('presentation',{}).get('visible_fps')},ensure_ascii=False),flush=True);return 0 if result['completed'] else 3


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group();mode.add_argument('--prepare',action='store_true');mode.add_argument('--local-authorized',action='store_true');a=parser.parse_args()
    if a.prepare:prepare_new()
    r=preflight()
    if not a.local_authorized:print('CPU combined dual image + TFix conf reader preflight PASS',r['scratch_initial_bytes']);return 0
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as lock1,(p.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as lock2:
        for lock in (lock1,lock2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        OUT.mkdir();return run(r)


if __name__=='__main__':sys.exit(main())
