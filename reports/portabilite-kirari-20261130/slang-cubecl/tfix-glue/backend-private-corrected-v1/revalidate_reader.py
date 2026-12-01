"""Revalidation CPU du lecteur terminé ; aucun nouveau GPU/reroll, aucun SHA avant inventé."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import tomllib
from zoneinfo import ZoneInfo

from qualify_reader import job,check,dump,sha,preflight,validate_phase


def stamp(text):
    found=re.search(r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\]',text,re.MULTILINE)
    check(found is not None,'date journal absente')
    return int(datetime.fromisoformat(found.group(1)).replace(tzinfo=ZoneInfo('Europe/Paris')).timestamp()*1e9)


if __name__=='__main__':
    out=job/'gpu-reader-no-span-v2';rec=preflight();identity=json.loads((out/'identity.json').read_text())
    check(identity['patch']==rec['reviewed_patch_sha256'] and identity['module']==rec['outputs']['kirari_backend_vulkan.so']['sha256'],'artefact différent')
    ram=Path(identity['ram']);check(ram.parent==Path('/dev/shm') and ram.name.startswith('kirari-tfix-vk-reader.'),'profil inattendu')
    for name,key in [('disabled-bin','disabled'),('diagnostic-bin','diagnostic')]:
        check(sha(ram/name/'kirari')==identity[key] and sha(ram/name/'kirari_backend_vulkan.so')==identity['module'],'binaire local différent')
    results={};logs={}
    for phase,p,i in [('disabled',False,False),('cold',True,False),('inject',True,True)]:
        log=(out/(phase+'.log')).read_text();logs[phase]=log
        command=json.loads((out/(phase+'.command.json')).read_text());argv=command['argv']
        check(command['private']==p and command['inject']==i and not command['bench_out'] and '--no-upscale' in argv and '--rife=0' in argv and '--start=220.0' in argv and not any(x.startswith('--bench-out') for x in argv),'commande différente')
        cfg=tomllib.loads((out/(phase+'.play.toml')).read_text())
        check(not cfg['image']['upscale'] and cfg['image']['temporal_fix']=='light' and not cfg['image']['temporal_fix_full'] and not cfg['grade']['enabled'] and cfg['interpolation']['factor']==0,'configuration différente')
        row=validate_phase(out,phase)
        with (out/(phase+'.tsv')).open(newline='') as f:pts=[int(r['pts_us']) for r in csv.DictReader(f,delimiter='\t') if r['fresh']=='1']
        summary=re.findall(r'présentation : niveau \w+, (\d+) présentées, (\d+) revenues \((\d+) écartées\), (\d+) perdues',log)
        check(summary and pts and row['fresh']==len(pts) and 219000000<=min(pts)<=221000000,'présentation/PTS')
        row.update(first_fresh_pts_us=min(pts),last_fresh_pts_us=max(pts),presentation=list(map(int,summary[-1])),log_sha256=hashlib.sha256(log.encode()).hexdigest())
        results[phase]=row
    check(results['cold']['constructed'] and not results['inject']['constructed'] and results['inject']['reopened_without_tfix'],'repli/cache non attesté')
    check(results['disabled']['first_fresh_pts_us']==results['inject']['first_fresh_pts_us'],'PTS après injection différent du témoin OFF')
    cold=logs['cold'];ids=re.findall(r'\[backend\] \[info\] (\S+-tfix-vk-private3-tuned) construit en ',cold)
    check(len(ids)==5 and len(set(ids))==5,'cinq constructions cold non attestées')
    begin_inject=stamp(logs['inject']);cache=ram/'profil/.cache/kirari/engines';files=sorted(cache.rglob('*.ajpvk'))
    check(len(files)==5,'cinq plans présents attendus');records={}
    for p in files:
        st=p.stat();check(any(re.fullmatch(re.escape(id)+r'-[0-9a-f]{16}\.ajpvk',p.name) for id in ids),'plan non construit au cold')
        check(st.st_mtime_ns<begin_inject and st.st_ctime_ns<begin_inject,'plan modifié pendant/après injection')
        records[str(p.relative_to(cache))]={'sha256_after':sha(p),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'ctime_ns':st.st_ctime_ns}
    # validate_phase() a précédemment refusé uniquement un libellé. Le test historique a
    # perdu sa variable `cold` SHA lors de cette exception; les empreintes avant restent inconnues.
    result={'functional_complete':True,'original_runner_exit':1,'original_runner_reason':'REOPEN literal lacking gpu prefix; process_run returned before validation',
            'phases':results,'cache':{'five_cold_ids':ids,'warm_no_build_log':True,'all_mtime_ctime_before_inject':True,'inject_start_ns':begin_inject,
            'sha_before_after_comparison':False,'sha_before_unavailable':'ancien script ne persistait pas sa variable cold avant validation inject',
            'after':records},'gpu_executed_by_revalidation':False,'scope':'preuves du run existant ; pas de reroll ni création de reçu historique'}
    dump(out/'offline-revalidation.json',result)
    print(json.dumps({'functional_complete':True,'phases':results,'cache_count':len(records),'sha_before_after_comparison':False},indent=2))
