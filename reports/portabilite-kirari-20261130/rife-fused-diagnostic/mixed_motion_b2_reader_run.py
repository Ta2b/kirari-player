#!/usr/bin/env python3
"""CPU preflight or single authorized direct-ring/real-reader phase for exact private B2 motion."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import mixed_motion_b2_reader_prepare as b
import mixed_motion_b2_stage as stage
import mixed_reader_qualify as common
import grid_variant_build as g
from mixed_wide_compare import inventory

MARK='RIFE_VK_MIXED_MOTION_B2_PRIVATE_V1'
PHASES=('ring-stress','ring-nia','reader-1x')


def preflight(phase):
    rec=json.loads(b.REC.read_text());out=b.REPORT/phase;common.check(not out.exists(),'phase déjà tentée, pas de reroll')
    for k in ('app','module'):common.check(g.sha(rec[k])==rec[k+'_sha256'],'app/module différent')
    common.check(g.sha(rec['ring_probe']['binary'])==rec['ring_probe']['sha256'],'probe ring différent')
    common.check(g.sha(rec['clip']['file'])==rec['clip']['sha256'] and g.sha(rec['model']['file'])==rec['model']['sha256'],'source/model différent')
    common.check(g.sha(Path(rec['settings'])/'play.toml')==rec['settings_sha256'],'réglages différents')
    common.check(inventory(Path(rec['cache']))==rec['cache_initial'],'cache lecteur privé différent')
    common.check(all(g.sha(Path(rec['models'])/n)==h for n,h in rec['models_sha256'].items()),'dérivés différents')
    for scene,proof in rec['quality'].items():
        q=b.eng.REPORT/f'gpu-425-1080-{scene}-v1.json';common.check(g.sha(q)==proof['receipt_sha256'],'reçu qualité changé')
        common.check(all(g.sha(stage.DEST/'425-1080'/scene/n)==h for n,h in proof['raw_sha256'].items()),'champs/dumps qualifiés changés')
    if phase in ('ring-nia','reader-1x'):
        first=b.REPORT/'ring-stress/result.json';common.check(json.loads(first.read_text())['completed'],'ring stress non qualifié')
    if phase=='reader-1x':common.check(json.loads((b.REPORT/'ring-nia/result.json').read_text())['completed'],'ring Nia non qualifié')
    else:
        scene='stress1080' if phase=='ring-stress' else 'nia1080';dest=b.RING/scene;common.check(not list(dest.iterdir()),'dumps ring préexistants')
        planned=5*1920*1080*8;used=sum(p.stat().st_size for p in b.RING.rglob('*') if p.is_file());common.check(used+planned+16*1024**2<=rec['ring_probe']['cap_bytes'],'cap scratch ring')
        common.check(shutil.disk_usage(b.RING).free>planned+64*1024**2,'disque insuffisant')
    return rec,out


def ring_validate(scene):
    directory=b.RING/scene;old=stage.DEST/'425-1080'/scene;result={}
    for scale in (1,2):
        h=1080*scale;w=1920*scale;p=directory/f'direct{scale}.rgba16';common.check(p.stat().st_size==h*w*8,'taille RGBA16 différente')
        actual=np.fromfile(p,'<u2').reshape(h,w,4);frozen=np.fromfile(old/f'warp{scale}.f16','<f2').astype(np.float32).reshape(3,h,w)
        teacher=np.full((h,w,4),65535,dtype='<u2');teacher[:,:,:3]=(np.clip(frozen,0.,1.).transpose(1,2,0)*np.float32(65535)+np.float32(.5)).astype('<u2')
        common.check(np.array_equal(actual,teacher),'ring direct différent du vrai warp déjà qualifié')
        if scale==1:common.check(g.sha(p)==g.sha(old/'ring1.rgba16'),'ring direct1 vs historique non bit exact')
        result[str(scale)]={'bit_exact':True,'rgba16_sha256':g.sha(p),'bytes':p.stat().st_size}
    return result


def reader(rec,out,result):
    cfg=Path(rec['settings']);stats=out/'frames.tsv';log=out/'reader.log';env=common.player_environment(Path(rec['profile']))
    for k in list(env):
        if k.startswith('KIRARI_AB_') or k in ('LD_PRELOAD','LD_AUDIT'):env.pop(k,None)
    env.update(KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE='1',VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    argv=[rec['app'],'play',rec['clip']['file'],'--debug','--mute','--no-resume','--present=wayland','--window=1920x1080','--work-height=0',
          '--rife=2','--motion=rife',f'--rife-model={rec["model"]["file"]}','--no-upscale','--no-scene-map','--no-span-reuse','--no-span-tiles','--sdr',f'--data-dir={cfg}',f'--stats={stats}']
    common.dump(out/'command.json',{'argv':argv,'env':{k:env.get(k) for k in ('XDG_CACHE_HOME','VK_ICD_FILENAMES','KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE')},'timeout_s':120});common.player_run(argv,log,120,env)
    text=log.read_text(errors='replace');required=('RIFE motion B2 privé demandé',MARK,'RIFE fusionné : six moteurs et noyaux de colle, flot et masque','RIFE mouvement : estimé en 1920x1080, warp en 1920x1080','profil GPU : warp et mélange')
    common.check(all(s in text for s in required),'route mouvement/fusion/consumer réelle incomplète')
    common.check(all(s not in text for s in ('RIFE fusionné indisponible','RIFE motion B2 privé refusé','RIFE Vulkan : image du réseau entier','construit en ','artefact réécrit')),'fallback ou construction inattendue')
    after=inventory(Path(rec['cache']));common.dump(out/'cache-after.json',after);common.check(after==rec['cache_initial'],'cache warm modifié')
    common.check(all(g.sha(Path(rec['models'])/n)==h for n,h in rec['models_sha256'].items()),'dérivé modifié')
    pairs=re.findall(r'RIFE[^\n]*?: (\d+) paires, (\d+) interpolées, (\d+) coupes de scène, (\d+) dessins tenus',text);common.check(pairs,'compteurs de paires absents');count,interp,cuts,held=(sum(int(r[i]) for r in pairs) for i in range(4));common.check(count>0 and interp>0 and cuts>0,'paires/coupe non attestées')
    with stats.open(newline='') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    fresh=[r for r in rows if r['fresh']=='1'];common.check(fresh and max(int(r['pts_us']) for r in fresh)>=int((rec['clip']['duration']-.5)*1e6),'EOF réel non attesté')
    visible=common.visible_stats(stats,rows);common.check(visible and visible['images_neuves']>0,'Wayland non confirmé')
    timings={}
    for k,label in (('engine','moteur RIFE fusionné 1920×1088'),('warp','warp et mélange')):
        m=re.search(r'profil GPU : '+re.escape(label)+r' · (\d+) mesures, total [^,]+, médiane ([0-9.]+) ms, p95 ([0-9.]+) ms',text);common.check(m,'profil GPU absent '+label)
        timings[k]={'samples':int(m[1]),'p50_ms':float(m[2]),'p95_ms':float(m[3])}
    fin=re.search(r'fin : (\d+) images neuves, (\d+) présentations, (\d+) sautées, (\d+) manquées',text);common.check(fin,'compteurs fin absents')
    result.update(completed=True,cache_unchanged=True,source_pairs=count,interpolated=interp,cuts=cuts,held=held,fresh=len(fresh),confirmed_fresh=visible['images_neuves'],
                  confirmed_fresh_hz=visible['images_neuves_s'],visible_p50_ms=visible['visible_p50_ms'],visible_p95_ms=visible['visible_p95_ms'],visible_p99_ms=visible['visible_p99_ms'],
                  dropped=int(fin[3]),missing=int(fin[4]),gpu_timings=timings,eof_last_pts_us=max(int(r['pts_us']) for r in fresh),
                  scope='real native1080 motion reader one functional warm run; pixel quality established separately on exact stress/Nia direct ring and independent fields; no ABBA or per-frame visual equivalence claim')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=PHASES,required=True);p.add_argument('--local-authorized',action='store_true');a=p.parse_args();rec,out=preflight(a.phase)
    if not a.local_authorized:print('CPU preflight PASS',a.phase);return 0
    result={'phase':a.phase,'completed':False,'prepare_sha256':g.sha(b.REC)}
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as lock1,(common.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as lock2:
        for lock in (lock1,lock2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();common.graphics_preflight(out);common.snapshot(out/'gpu-before.csv')
        try:
            if a.phase=='reader-1x':reader(rec,out,result)
            else:
                scene='stress1080' if a.phase=='ring-stress' else 'nia1080';tag='[.rife_motion_b2_ring_'+('stress' if a.phase=='ring-stress' else 'nia')+']'
                argv=['timeout','60',rec['ring_probe']['binary'],tag];env=os.environ.copy();env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
                common.dump(out/'command.json',{'argv':argv});log=out/'capture.log'
                with log.open('wb') as f:p=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT)
                result['exit_code']=p.returncode;common.check(p.returncode==0,'sonde ring rouge')
                text=log.read_text();m=re.search(r'All tests passed \((\d+) assertions in 1 test case\)',text);common.check(m and '734b8f770247bd1e82eb5a94bb031e31' in text,'preuve ring invalide');result.update(assertions=int(m[1]),rings=ring_validate(scene),completed=True)
        except Exception as e:result['reason']=str(e)
        finally:common.snapshot(out/'gpu-after.csv');common.dump(out/'result.json',result)
    print(json.dumps(result,ensure_ascii=False));return 0 if result['completed'] else 3


if __name__=='__main__':sys.exit(main())
