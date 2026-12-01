#!/usr/bin/env python3
"""Distinct practical reader contract: native 1080p24, TemporalFix ON, SPAN/RIFE OFF."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

import prepare as p
import reader_prepare as b
import reader_run as rr
from reader_run import common, presentation_evidence

HERE=p.HERE/'reader-tfix-only';REC=HERE/'prepare.json';OUT=HERE/'abba'
SCHEDULE=b.SCHEDULE
FPS=24000/1001


def prepare_new():
    assert not HERE.exists()
    old=json.loads(b.REC.read_text());failed=json.loads((b.HERE/'abba/summary.json').read_text());assert not failed['completed'] and len(failed['rows'])==1 and failed['rows'][0]['reason']=='PTS/présentation insuffisants'
    # Existing cloned profiles remain untouched: preserve the old ABBA stop and allocate only new settings directories.
    ff=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=avg_frame_rate,r_frame_rate,width,height','-of','json',old['source']['path']],text=True,timeout=30);meta=json.loads(ff)['streams'];assert meta==[{'width':1920,'height':1080,'r_frame_rate':'24000/1001','avg_frame_rate':'24000/1001'}]
    argv=[x for x in old['argv_template'] if not any(x.startswith(k) for k in ('--model=','--rife-model=','--rife=','--motion='))];argv.extend(['--no-upscale','--rife=0'])
    profiles={}
    for v,z in old['profiles'].items():
        assert b.inventory(Path(z['cache']))==z['cache_initial'];a=dict(z);a['settings']={}
        for variant,name in SCHEDULE:
            if variant!=v:continue
            old_cfg=Path(z['settings'][name]['path'])/'play.toml';assert p.sha(old_cfg)==z['settings'][name]['sha256'];cfg=Path(z['folder'])/('native-settings-'+name);cfg.mkdir()
            text=p.replace(old_cfg.read_text(),'upscale = true','upscale = false');inst=next(x for x in text.splitlines() if x.startswith('install_dir = '));text=p.replace(text,inst,f'install_dir = "{cfg/"moteurs"}"');(cfg/'play.toml').write_text(text)
            a['settings'][name]={'path':str(cfg),'sha256':p.sha(cfg/'play.toml')}
        profiles[v]=a
    result=dict(old);result.update(scope='Native 1080p24 TemporalFix ON, SPAN/RIFE OFF, fixed source clock target 23.976fps and 95% of that minimum; not the historic saturated 4K chain. Old stop preserved.',failed_fullchain_sha256=p.sha(b.HERE/'abba/summary.json'),parent_prepare_sha256=p.sha(b.REC),source_frame_rate='24000/1001',source_probe=meta,argv_template=argv,profiles=profiles)
    g=dict(old['guards']);g.update(min_visible_fps=FPS*0.95,max_missing=7,min_tfix_passes=130,real_time_goal_fps=FPS,min_motion_passes=0);result['guards']=g
    HERE.mkdir();REC.write_text(json.dumps(result,indent=2)+'\n')


def preflight():
    assert not OUT.exists();r=json.loads(REC.read_text());old=json.loads(b.REC.read_text());common.check(p.sha(b.REC)==r['parent_prepare_sha256'] and p.sha(b.HERE/'abba/summary.json')==r['failed_fullchain_sha256'],'reçus historiques modifiés')
    ss=Path(r['source']['path']).stat();common.check((ss.st_size,ss.st_ino,ss.st_mtime_ns)==(r['source']['bytes'],r['source']['inode'],r['source']['mtime_ns']),'vidéo a changé depuis SHA')
    common.check(p.sha(r['tfix_source']['path'])==r['tfix_source']['sha256'],'source TFix différente')
    for v,z in r['programs'].items():common.check(p.sha(z['app'])==z['app_sha256'] and p.sha(z['module'])==z['module_sha256'],'app/module différent '+v)
    for v,z in r['profiles'].items():
        common.check(b.inventory(Path(z['cache']))==z['cache_initial']==old['profiles'][v]['cache_initial'],'profil privé cache modifié '+v)
        common.check(all(p.sha(Path(z['models'])/n)==h for n,h in r['derived_sha256'].items()),'dérivés changés')
        common.check(all(p.sha(Path(x['path'])/'play.toml')==x['sha256'] for x in z['settings'].values()),'settings changés')
    return r


def one(r,v,name,folder):
    profile=r['profiles'][v];cache=Path(profile['cache']);cfg=Path(profile['settings'][name]['path']);program=r['programs'][v];before=b.inventory(cache);common.check(before==profile['cache_initial'],'cache avant différent')
    env=common.player_environment(Path(profile['folder']));env={k:x for k,x in env.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT','LD_LIBRARY_PATH')}
    env.update(KIRARI_AB_TFIX_VK_PRIVATE='1',VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',LD_LIBRARY_PATH=r['public_lib_dir'],SDL_VIDEODRIVER='wayland')
    argv=[program['app'],*r['argv_template'],f'--data-dir={cfg}',f'--stats={folder/"frames.tsv"}'];common.dump(folder/'command.json',{'argv':argv,'timeout_s':180,'env':{k:env.get(k) for k in ('KIRARI_AB_TFIX_VK_PRIVATE','XDG_CACHE_HOME','LD_LIBRARY_PATH','VK_ICD_FILENAMES')}})
    common.graphics_preflight(folder);common.snapshot(folder/'gpu-before.csv');result={'variant':v,'phase':name,'completed':False}
    try:
        log=folder/'reader.log';common.player_run(argv,log,180,env);text=log.read_text(errors='strict');ev=presentation_evidence(str(folder/'frames'));g=r['guards'];result['presentation']=ev
        common.check(not ev['validation'] and ev['coverage']>=g['min_feedback'] and ev['first_pts_us']==g['first_pts_us'] and ev['media_span_us']>=g['min_media_span_us'] and ev['last_pts_us']<=g['max_last_pts_us'],'PTS/présentation insuffisants')
        common.check('backend Vulkan : NVIDIA GeForce RTX 4070 Ti' in text and rr.TFIX in text and 'SDR output' in text and all(x not in text for x in ('profil GPU · grade HDR','TensorRT 11.5 : bibliothèque chargée','TFIX_VK_PRIVATE_INJECTION','TemporalFix Vulkan privé refusé','lecture sans elle','repli Vulkan','construit en ','artefact réécrit','profil GPU : rôle agrandissement','profil GPU : rôle interpolation','RIFE ×2 :','SPAN ×2 ·')),'route/refus/repli inattendu')
        after=b.inventory(cache);common.dump(folder/'cache-after.json',after);common.check(after==before,'plans/autotune warm modifiés');common.check(all(p.sha(Path(profile['models'])/n)==h for n,h in r['derived_sha256'].items()),'dérivés warm modifiés')
        present=re.findall(r'présentation : niveau wayland, (\d+) présentées, (\d+) revenues \((\d+) écartées\), (\d+) perdues',text);tfix=re.findall(r'stabilisation temporelle : (\d+) passes, (\d+) reflétées à un bord, (\d+) ingestions brutes encodées une fois',text)
        common.check(len(present)==len(tfix)==1 and int(present[0][3])<=g['max_display_lost'] and int(tfix[0][0])>=g['min_tfix_passes'] and int(tfix[0][2])>=int(tfix[0][0]),'compteurs réels TFix/presentation')
        result['tfix_counts']=list(map(int,tfix[0]));result['cache_unchanged']=True
        common.check(ev['visible_fps']>=g['min_visible_fps'] and ev['missing']<=g['max_missing'] and ev['dropped']==0,'cadence native 23.976fps non tenue à 95%')
        result['completed']=True
    except Exception as e:result['reason']=str(e)
    finally:common.snapshot(folder/'gpu-after.csv');common.dump(folder/'result.json',result)
    print(json.dumps({k:result.get(k) for k in ('variant','phase','completed','reason','tfix_counts')}|{'visible_fps':result.get('presentation',{}).get('visible_fps')},ensure_ascii=False),flush=True);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group();mode.add_argument('--prepare',action='store_true');mode.add_argument('--local-authorized',action='store_true');a=parser.parse_args()
    if a.prepare:prepare_new()
    r=preflight()
    if not a.local_authorized:print('CPU TFix native reader preflight PASS');return 0
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as lock1,(p.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as lock2:
        for lock in (lock1,lock2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        OUT.mkdir();common.dump(OUT/'identity.json',{'prepare_sha256':p.sha(REC),'schedule':r['schedule']});rows=[]
        for v,name in r['schedule']:
            folder=OUT/name;folder.mkdir();result=one(r,v,name,folder);rows.append(result)
            if not result['completed']:break
        good=len(rows)==4 and all(z['completed'] for z in rows);summary={'completed':good,'rows':rows,'scope':r['scope']}
        if good:
            fields=('fresh','feedback','visible_fps','visible_p50_ms','visible_p95_ms','visible_p99_ms','missing','dropped');summary['median_two_runs']={v:{k:statistics.median(z['presentation'][k] for z in rows if z['variant']==v) for k in fields}|{'tfix_passes':statistics.median(z['tfix_counts'][0] for z in rows if z['variant']==v)} for v in ('base','candidate')}
        common.dump(OUT/'summary.json',summary);return 0 if good else 3


if __name__=='__main__':sys.exit(main())
