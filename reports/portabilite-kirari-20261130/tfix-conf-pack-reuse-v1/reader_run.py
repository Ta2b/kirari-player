#!/usr/bin/env python3
"""CPU preflight or reserved real reader ABBA, preserve prior private4 full-chain guards."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import statistics
import sys

import prepare as p
import reader_prepare as b
sys.path.insert(0,str(p.HERE.parent/'rife-fused-diagnostic'))
import mixed_reader_qualify as common
sys.path.insert(0,str(p.ROOT/'tools/bench'))
from nvidia_ablation_e2e import presentation_evidence

ROUTE='RIFE ×2 · rife_v4.25 · SPAN ×2 · 2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16 FP16 · vulkan · 1920x1080 → 3840x2160'
TFIX='stabilisation temporelle light fusionnée : temporalfix_s1_v1.1_op18_fp16.onnx en 1920x1080, réseau à demi-taille'


def preflight():
    r=json.loads(b.REC.read_text());out=b.HERE/'abba';common.check(not out.exists(),'groupe déjà tenté')
    common.check(p.sha(p.REC)==r['prepare_sha256'] and p.sha(p.HERE/'abba/summary.json')==r['isolated_abba_sha256'],'reçu qualité modifié')
    stat=Path(r['source']['path']).stat();common.check((stat.st_size,stat.st_ino,stat.st_mtime_ns)==(r['source']['bytes'],r['source']['inode'],r['source']['mtime_ns']),'vidéo a changé depuis SHA')
    for v,z in r['programs'].items():common.check(p.sha(z['app'])==z['app_sha256'] and p.sha(z['module'])==z['module_sha256'],'app/module différent '+v)
    common.check(all(p.sha(z['path'])==z['sha256'] for z in [*r['model_paths'].values(),r['tfix_source']]),'modèles changés')
    for v,z in r['profiles'].items():
        common.check(b.inventory(Path(z['cache']))==z['cache_initial'],'profil privé cache modifié '+v)
        common.check(all(p.sha(Path(z['models'])/n)==h for n,h in r['derived_sha256'].items()),'dérivés changés')
        common.check(all(p.sha(Path(x['path'])/'play.toml')==x['sha256'] for x in z['settings'].values()),'settings changés')
    return r,out


def one(r,v,name,folder):
    profile=r['profiles'][v];cache=Path(profile['cache']);cfg=Path(profile['settings'][name]['path']);program=r['programs'][v];before=b.inventory(cache);common.check(before==profile['cache_initial'],'cache avant différent')
    env=common.player_environment(Path(profile['folder']));env={k:x for k,x in env.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT','LD_LIBRARY_PATH')}
    env.update(KIRARI_AB_TFIX_VK_PRIVATE='1',VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',LD_LIBRARY_PATH=r['public_lib_dir'],SDL_VIDEODRIVER='wayland')
    argv=[program['app'],*r['argv_template'],f'--data-dir={cfg}',f'--stats={folder/"frames.tsv"}'];common.dump(folder/'command.json',{'argv':argv,'timeout_s':180,'env':{k:env.get(k) for k in ('KIRARI_AB_TFIX_VK_PRIVATE','XDG_CACHE_HOME','LD_LIBRARY_PATH','VK_ICD_FILENAMES')}})
    common.graphics_preflight(folder);common.snapshot(folder/'gpu-before.csv');result={'variant':v,'phase':name,'completed':False}
    try:
        log=folder/'reader.log';common.player_run(argv,log,180,env);text=log.read_text(errors='strict');ev=presentation_evidence(str(folder/'frames'));g=r['guards'];result['presentation']=ev
        common.check(not ev['validation'] and ev['coverage']>=g['min_feedback'] and ev['first_pts_us']==g['first_pts_us'] and ev['media_span_us']>=g['min_media_span_us'] and ev['last_pts_us']<=g['max_last_pts_us'],'PTS/présentation insuffisants')
        common.check('backend Vulkan : NVIDIA GeForce RTX 4070 Ti' in text and ROUTE in text and TFIX in text and 'SDR output' in text and all(x not in text for x in ('profil GPU · grade HDR','TensorRT 11.5 : bibliothèque chargée','TFIX_VK_PRIVATE_INJECTION','TemporalFix Vulkan privé refusé','SPAN refusé après la préparation','lecture sans elle','RIFE à la place','repli Vulkan','construit en ','artefact réécrit')),'route/refus/repli inattendu')
        after=b.inventory(cache);common.dump(folder/'cache-after.json',after);common.check(after==before,'plans/autotune warm modifiés');common.check(all(p.sha(Path(profile['models'])/n)==h for n,h in r['derived_sha256'].items()),'dérivés warm modifiés')
        motion=re.findall(r'RIFE ×2 : (\d+) paires, (\d+) interpolées',text);span=re.findall(r'profil GPU : moteur 3×1080×1920 · (\d+) mesures',text);present=re.findall(r'présentation : niveau wayland, (\d+) présentées, (\d+) revenues \((\d+) écartées\), (\d+) perdues',text)
        tfix=re.findall(r'stabilisation temporelle : (\d+) passes, (\d+) reflétées à un bord, (\d+) ingestions brutes encodées une fois',text)
        common.check(len(motion)==len(span)==len(present)==len(tfix)==1 and int(motion[0][1])>=g['min_motion_passes'] and int(span[0])>0 and int(present[0][3])<=g['max_display_lost'] and int(tfix[0][0])>=g['min_tfix_passes'] and int(tfix[0][2])>=int(tfix[0][0]),'compteurs réels TFix/SPAN/RIFE/presentation')
        cadence=re.findall(r'pertes de l.affichage (\d+).*?pertes du GPU (\d+)',text);common.check(len(cadence)==1,'compteurs cadence absents')
        result.update(completed=True,cache_unchanged=True,span_count=int(span[0]),motion_counts=list(map(int,motion[0])),tfix_counts=list(map(int,tfix[0])),cadence_losses=list(map(int,cadence[0])),stage_logs=re.findall(r'profil GPU : ([^\n]+)',text))
    except Exception as e:result['reason']=str(e)
    finally:common.snapshot(folder/'gpu-after.csv');common.dump(folder/'result.json',result)
    print(json.dumps({k:result.get(k) for k in ('variant','phase','completed','reason','span_count','motion_counts','tfix_counts','cadence_losses')}|{'visible_fps':result.get('presentation',{}).get('visible_fps')},ensure_ascii=False),flush=True);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--local-authorized',action='store_true');a=parser.parse_args();r,out=preflight()
    if not a.local_authorized:print('CPU TFix conf reader ABBA preflight PASS');return 0
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as lock1,(p.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as lock2:
        for lock in (lock1,lock2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();common.dump(out/'identity.json',{'prepare_sha256':p.sha(b.REC),'schedule':r['schedule']});rows=[]
        for v,name in r['schedule']:
            folder=out/name;folder.mkdir();result=one(r,v,name,folder);rows.append(result)
            if not result['completed']:break
        good=len(rows)==4 and all(z['completed'] for z in rows);summary={'completed':good,'rows':rows,'scope':'ABBA reader exact full-chain private4 TFix light ON both; isolated bit-identical output prior; true presentation descriptive; TFix GPU stage not separately instrumented in reader'}
        if good:
            fields=('fresh','feedback','visible_fps','visible_p50_ms','visible_p95_ms','visible_p99_ms','missing','dropped');summary['median_two_runs']={v:{k:statistics.median(z['presentation'][k] for z in rows if z['variant']==v) for k in fields}|{'tfix_passes':statistics.median(z['tfix_counts'][0] for z in rows if z['variant']==v),'motion_interpolations':statistics.median(z['motion_counts'][1] for z in rows if z['variant']==v),'span_passes':statistics.median(z['span_count'] for z in rows if z['variant']==v)} for v in ('base','candidate')}
        common.dump(out/'summary.json',summary);return 0 if good else 3


if __name__=='__main__':sys.exit(main())
