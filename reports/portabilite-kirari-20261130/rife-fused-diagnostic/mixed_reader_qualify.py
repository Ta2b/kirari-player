#!/usr/bin/env python3
"""Reader functional qualification. CPU by default; each real phase requires explicit authorization and locks."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import mixed_engine_build as b
import mixed_reader_prepare as prep

ROOT=b.g.ROOT;REPORT=b.REPORT;PRIVATE=prep.PRIVATE;RECEIPT=prep.REC
from lecture import player_environment,run as player_run
from banc_resume import visible_stats

MARK='RIFE_VK_MIXED_PRIVATE_V1'
DEVICE='734b8f770247bd1e82eb5a94bb031e31'


def check(ok,msg):
    if not ok:raise RuntimeError(msg)


def dump(path,data):
    with path.open('x') as f:json.dump(data,f,indent=2,ensure_ascii=False);f.write('\n')


def hashes(folder):return {p.name:prep.sha(p) for p in folder.glob('*.ajpvk')}


def inventory(folder):
    return {p.name:{'sha256':prep.sha(p),'inode':p.stat().st_ino,'mtime_ns':p.stat().st_mtime_ns}
            for p in sorted([*folder.glob('*.ajpvk'),folder/'autotune.tsv'])}


def preflight(phase,preflight_retry=False):
    rec=json.loads(RECEIPT.read_text());build=json.loads(b.RESULT.read_text())
    check(prep.sha(build['reader']['file'])==rec['reader_sha256']==build['reader']['stock_sha256'],'lecteur stock différent')
    check(prep.sha(build['module']['file'])==rec['module_sha256'],'module différent')
    check(prep.sha(rec['clip']['file'])==rec['clip']['sha256'] and rec['clip']['size']==[640,360] and rec['clip']['frames']==192,'clip différent')
    check(prep.sha(rec['rife_model']['path'])==rec['rife_model']['sha256'],'RIFE source changé')
    check(prep.sha(rec['span_model_optional']['path'])==rec['span_model_optional']['sha256'],'SPAN source changé')
    cache=Path(rec['cache_root']);eng=cache/'engines/vulkan';derived=cache/'modeles'
    expected_cache=rec['cache_sha256']
    if phase in ('warm','span'):
        # The real initial reader retained the original red receipt: it selected strict=true, a distinct
        # cache class. Only the independent 3/3 exact strict-engine oracle may authorize this warm run.
        functional=json.loads((REPORT/'reader-initial-v2-functional-audit.json').read_text())
        check(functional['status']=='functional-pass-cache-class-mismatch' and functional['original_cache_sha256']==expected_cache,'preuve initiale distincte invalide')
        strict=functional['strict_cache_sha256'];check(len(strict)==6 and not (set(strict)&set(expected_cache)),'classe strict incorrecte')
        build_strict=json.loads((REPORT/'strict-stage-build-v1.json').read_text())
        check(build_strict['strict_cache_sha256']==strict and build_strict['reader_module_sha256']==rec['module_sha256'],'qualification moteur strict différente')
        for scene in ('stress','anime','calibration'):
            row=json.loads((REPORT/f'strict-stage-{scene}-v1.json').read_text())
            check(row['status']=='completed' and row['admitted_55db'] and row['cache_and_inode_mtime_unchanged'] and row['build_sha256']==prep.sha(REPORT/'strict-stage-build-v1.json'),f'oracle strict {scene} absent/rouge')
        expected_cache=expected_cache|strict
    check(hashes(eng)==expected_cache and prep.sha(eng/'autotune.tsv')==rec['autotune_sha256'],'cache warm exact ou autotune différents')
    rec['expected_cache_for_phase']=expected_cache
    check(all(prep.sha(derived/n)==h for n,h in rec['derived_model_sha256'].items()),'modèles dérivés différents')
    check(prep.sha(PRIVATE/f'settings-{phase}'/'play.toml')==rec['settings_sha256'][phase],'profil phase différent')
    if preflight_retry:
        check(phase=='initial','reprise seulement pour le prévol initial')
        failed=REPORT/'reader-initial-v1'
        check(failed.is_dir() and {p.name for p in failed.iterdir()}=={'pmon-before.txt'},'précédent lancement non strictement arrêté avant lecture')
    out=REPORT/f'reader-{phase}-v{2 if preflight_retry else 1}';check(not out.exists(),'phase déjà effectuée')
    if phase=='span':
        warm=json.loads((REPORT/'reader-warm-v1/result.json').read_text());check(warm.get('completed'),'phase warm verte requise')
    return rec,build,out


def desktop_proc(pid,kind,pmon_name):
    """Classify graphics processes by actual procfs executable and argv, not truncated pmon names."""
    if kind not in ('G','C+G'):return False,'',[],'type-refused'
    # Same exact pmon-name allowlist already qualified by the adjacent TFix reader. In particular
    # kwin_wayland is not an ambiguous/truncated process. Do not require its inaccessible /proc/exe.
    known={'kwin_wayland','plasmashell','polkit-kde-auth','Xwayland','Code','Codex'}
    if pmon_name in known:return True,'',[],'exact-known-pmon-name'
    d=Path('/proc')/str(pid)
    exe=os.readlink(d/'exe');argv=(d/'cmdline').read_bytes().split(b'\0');args=[x.decode(errors='strict') for x in argv if x]
    if len(args)==1:args=shlex.split(args[0])  # Chromium sometimes publishes one title containing arguments
    if kind == 'G' and pmon_name == 'krunner' and exe == '/usr/bin/krunner':
        return True, exe, args, 'exact-kde-launcher'
    if kind == 'G' and pmon_name == 'systemsettings' and exe == '/usr/bin/systemsettings':
        return True, exe, args, 'exact-idle-kde-settings'
    if pmon_name == 'vesktop' and exe == '/usr/lib/electron44/electron' and '--type=gpu-process' in args:
        return True, exe, args, 'exact-idle-vesktop'
    # Only the two exact binaries and GPU child flag already verified by the TFix reader.
    allow={'/opt/brave-bin/brave','/usr/lib/electron42/electron'}
    ok=exe in allow and '--type=gpu-process' in args
    return ok,exe,args,'exact-proc-exe-and-argv'


def graphics_preflight(out):
    pmon=subprocess.check_output(['nvidia-smi','pmon','-s','u','-d','1','-c','3'],text=True,timeout=7)
    (out/'pmon-before.txt').write_text(pmon);identity={}
    for line in pmon.splitlines():
        f=line.split()
        if not f or f[0].startswith('#') or (len(f)>1 and f[1]=='-'):continue
        check(len(f)>=10 and f[1].isdigit(),'format pmon inattendu')
        pid=int(f[1]);kind=f[2]
        check(f[5] in ('0','-') and f[6] in ('0','-'),'encode/décode concurrent')
        try:ok,exe,args,method=desktop_proc(pid,kind,f[9])
        except (OSError,UnicodeError,ValueError):
            identity[pid]={'kind':kind,'pmon_name':f[9],'admitted':False,'method':'identity-unverifiable'}
            dump(out/'process-identity.json',identity)
            raise RuntimeError(f'identité graphique non vérifiable pid {pid}')
        identity[pid]={'kind':kind,'pmon_name':f[9],'exe':exe,'gpu_process_arg':('--type=gpu-process' in args),'method':method,'admitted':ok}
        if method == 'exact-kde-launcher' and (f[3] not in ('0','-') or f[4] not in ('0','-')):
            ok=False;identity[pid]['admitted']=False
        if method in ('exact-idle-vesktop','exact-idle-kde-settings') and any(value not in ('0','-') for value in f[3:9]):
            ok=False;identity[pid]['admitted']=False
        if not ok:
            dump(out/'process-identity.json',identity);raise RuntimeError(f'charge non graphique/concurrente pid {pid}: {exe}')
    dump(out/'process-identity.json',identity)
    # /proc comm is limited to 15 chars; pmon above still validates every GPU PID.
    for proc in ('kirari','trtexec','nvcc','rife-mixed-prob','strict-stage-pr'):
        check(subprocess.run(['pgrep','-x',proc],stdout=subprocess.DEVNULL).returncode==1,f'processus {proc} concurrent')


def snapshot(path):
    line=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version,temperature.gpu,power.draw,memory.used,utilization.gpu','--format=csv,noheader'],text=True,timeout=10)
    path.write_text(line)
    check('RTX 4070 Ti' in line and '620.70.06' in line,'appareil/pilote GPU inattendu')


def run_phase(phase,rec,build,out):
    # The script itself holds both locks. Do not double-wrap this command in flock.
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as b_lock:
        for lock in (a,b_lock):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();graphics_preflight(out);snapshot(out/'gpu-before.csv')
        env=player_environment(PRIVATE)
        check(Path(env['HOME'])==Path(rec['profile']) and Path(env['XDG_CACHE_HOME'])/'kirari'==Path(rec['cache_root']),'profil non privé')
        for key in list(env):
            if key.startswith('KIRARI_AB_') or key in ('LD_PRELOAD','LD_AUDIT'):env.pop(key,None)
        env.update(KIRARI_AB_RIFE_VK_GRID_PRIVATE='1',VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
        settings=PRIVATE/f'settings-{phase}';stats=out/'frames.tsv';log=out/'reader.log'
        eng=Path(rec['cache_root'])/'engines/vulkan';before=inventory(eng)
        dump(out/'cache-before.json',before)
        argv=[build['reader']['file'],'play',rec['clip']['file'],'--debug','--mute','--no-resume','--present=wayland','--window=640x360',
              '--work-height=0','--rife=2','--motion=rife','--rife-image',f'--rife-model={rec["rife_model"]["path"]}',
              '--no-scene-map','--no-span-reuse','--no-span-tiles','--sdr',f'--data-dir={settings}',f'--stats={stats}']
        if phase!='span':argv+=['--no-upscale']
        else:argv+=[f'--model={rec["span_model_optional"]["path"]}']
        # Warm phase exercises explicit seek from the first excerpt to the second and then real EOF.
        # Initial and SPAN phases read all 192 frames, no artificial --seconds or early quit.
        if phase=='warm':argv+=['--keys=1.0:Right']
        check(not any(x.startswith(('--seconds','--bench-out')) for x in argv),'EOF/repli test invalidé')
        dump(out/'command.json',{'argv':argv,'env':{k:env[k] for k in ('HOME','XDG_CACHE_HOME','KIRARI_AB_RIFE_VK_GRID_PRIVATE','VK_ICD_FILENAMES')},'timeout_s':240 if phase=='span' else 90})
        (out/'play.toml').write_text((settings/'play.toml').read_text())
        result={'phase':phase,'completed':False,'scope':'functional reader only, no timing conclusion, private module opt-in'}
        try:
            player_run(argv,log,240 if phase=='span' else 90,env)
            text=log.read_text(errors='replace')
            check('backend Vulkan' in text and MARK in text and 'RIFE fusionné : six moteurs et noyaux de colle, image' in text,'route mixed non attestée')
            check('RIFE fusionné indisponible' not in text and 'RIFE entier' not in text and 'profil GPU · grade HDR' not in text,'repli/grade inattendu')
            counts=re.findall(r'RIFE[^\n]*?: (\d+) paires, (\d+) interpolées, (\d+) coupes de scène, (\d+) dessins tenus',text)
            check(counts,'compteurs RIFE absents');pairs,interpolated,cuts,held=(sum(int(row[i]) for row in counts) for i in range(4))
            check(pairs>0 and interpolated>0,'aucune paire réelle interpolée')
            if phase!='warm':check(cuts>0,'coupe attendue non détectée')
            with stats.open(newline='') as f:rows=list(csv.DictReader(f,delimiter='\t'))
            fresh=[r for r in rows if r.get('fresh')=='1'];check(fresh,'aucune image fraîche')
            if phase=='warm':
                # Scripted --keys uses a different journal marker than an interactive seek.
                # Require the actual jump in presented PTS near the requested 5s (±2 source frames).
                jumps=[int(y['pts_us'])-int(x['pts_us']) for x,y in zip(fresh,fresh[1:])]
                check(('--keys : Right' in text or 'action : seek' in text) and
                      any(abs(j-5_000_000)<=2*1_000_000*1001/24000 for j in jumps),'seek warm absent')
            max_pts=max(int(r['pts_us']) for r in fresh);check(max_pts>=int((rec['clip']['duration']-.5)*1e6),'EOF non attesté par PTS final')
            visible=visible_stats(stats,rows);check(visible and visible['images_neuves']>0,'aucune présentation Wayland confirmée')
            actual=hashes(eng);base=rec['expected_cache_for_phase']
            after=inventory(eng);dump(out/'cache-after.json',after)
            check(all(actual.get(n)==v for n,v in base.items()),'plan RIFE changé')
            if phase!='span':
                check(actual==base and prep.sha(eng/'autotune.tsv')==rec['autotune_sha256'] and before==after,'cache warm a modifié des artefacts')
                check('construit en ' not in text,'construction inattendue sur warm')
            else:
                extra=set(actual)-set(base);check(len(extra)==1 and 'SPAN' in next(iter(extra)),'SPAN optionnel absent ou autres plans reconstruits')
            check('SPAN refusé après la préparation' not in text,'repli SPAN inattendu')
            result.update(completed=True,pairs=pairs,interpolated=interpolated,cuts=cuts,held=held,fresh=len(fresh),confirmed_fresh=visible['images_neuves'],
                          eof_last_fresh_pts_us=max_pts,cache_sha256=actual,autotune_sha256=prep.sha(eng/'autotune.tsv'),
                          scene_cut_expected=(phase!='warm'),seek_expected=(phase=='warm'))
        except Exception as e:result['reason']=str(e)
        finally:
            snapshot(out/'gpu-after.csv');dump(out/'result.json',result)
        print(json.dumps(result,ensure_ascii=False));return 0 if result['completed'] else 3


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=('initial','warm','span'),required=True);p.add_argument('--local-authorized',action='store_true');p.add_argument('--preflight-retry',action='store_true');a=p.parse_args()
    rec,build,out=preflight(a.phase,a.preflight_retry)
    if not a.local_authorized:print('CPU PASS private module/reader/source/6 caches, phase',a.phase)
    else:sys.exit(run_phase(a.phase,rec,build,out))
