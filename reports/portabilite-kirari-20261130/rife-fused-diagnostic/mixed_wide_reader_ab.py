#!/usr/bin/env python3
"""True-reader 1080 strict image-only A/B ABBA. CPU preflight normally; GPU only explicit reservation."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import statistics
import sys

import mixed_wide_reader_prepare as b
import mixed_reader_qualify as common
import mixed_wide_cpu as wide
from mixed_wide_compare import inventory
import mixed_wide_stock_adopt as adoption

REPORT=b.REPORT;ROOT=b.ROOT
MARK='RIFE_VK_MIXED_WIDE_PRIVATE_V1'
SCHEDULE=(('stock','a1'),('mixed','b1'),('mixed','b2'),('stock','a2'))


def preflight(case,resume=False):
    rec=json.loads(b.REC.read_text());c,adopted=adoption.load_contract(rec,case)
    common.check(wide.sha(rec['clip']['file'])==rec['clip']['sha256'] and rec['clip']['frames']==192,'clip différent')
    common.check(wide.sha(c['whole']['file'])==c['whole']['sha256'],'source ONNX différente')
    for variant,program in rec['programs'].items():
        common.check(wide.sha(program['app'])==program['app_sha256'] and wide.sha(program['module'])==program['module_sha256'],'binaire différent')
        v=c['variants'][variant];cache=inventory(Path(v['cache']));common.check({n:r['sha256'] for n,r in cache.items()}==v['cache_sha256'],'cache exact différent')
        derived=Path(v['cache']).parents[1]/'modeles';common.check(all(wide.sha(derived/n)==h for n,h in v['derived_sha256'].items()),'dérivés différents')
    # No timing comparison before both actual routes passed the same independent whole/crop 55dB gate
    # on the very same stress and Nia tensors, with exact artifacts.
    quality={}
    for scene in ('stress1080','nia1080'):
        stock=REPORT/f'stock-{case}-{scene}-v1.json';mixed=wide.REPORT/f'gpu-{case}-{scene}-v1.json'
        historical_adoption=adopted is not None and scene=='stress1080'
        if historical_adoption:stock=adoption.diagnostic_file(case)
        a=json.loads(stock.read_text());z=json.loads(mixed.read_text());common.check(a['status']==('diagnostic-captured-shader-drift-quality-green' if historical_adoption else 'completed') and z['status']=='completed' and a['admitted_55db'] and z['admitted_55db'],'parité indépendante stock/mixed manquante ou rouge')
        common.check((historical_adoption or a['cache_sha_inode_mtime_unchanged']) and wide.sha(mixed)==c['mixed_quality_receipts'][scene],'artefact qualité différent')
        quality[scene]={'stock_sha256':wide.sha(stock),'mixed_sha256':wide.sha(mixed),'stock_psnr':a['output_to_whole']['db_unit'],'mixed_psnr':z['output_to_whole']['db_unit']}
    if adopted is not None:quality['local_stock_adoption_sha256']=wide.sha(adoption.adoption_file(case))
    for v,n in SCHEDULE:
        cfg=c['variants'][v]['settings'][n];common.check(wide.sha(Path(cfg['path'])/'play.toml')==cfg['sha256'],'réglages différents')
    out=REPORT/f'abba-{case}-v{2 if resume else 1}';common.check(not out.exists(),'groupe déjà lancé')
    return rec,c,quality,out


def parse_reader(case,variant,name,rec,c,folder,before):
    stats=folder/'frames.tsv';text=(folder/'reader.log').read_text(errors='replace');cache=Path(c['variants'][variant]['cache'])
    common.check('backend Vulkan' in text and 'profil GPU · grade HDR' not in text,'backend/grade inattendu')
    if variant=='mixed':
        common.check(MARK in text and 'RIFE fusionné : six moteurs et noyaux de colle, image' in text and 'RIFE fusionné indisponible' not in text,'route mixte/repli inattendu')
        motor_label='moteur RIFE fusionné 1920×1088'
    else:
        expected=[n for n in c['variants']['stock']['cache_sha256'] if n.endswith('.ajpvk')];common.check(len(expected)==1,'identité whole ambiguë')
        common.check(MARK not in text and 'RIFE fusionné non utilisé : ce moteur ne le fait pas' in text and 'moteur RIFE '+expected[0] in text,'route whole stock inattendue')
        motor_label='moteur 11×1088×1920'
    common.check('construit en ' not in text and 'artefact réécrit' not in text,'rebuild inattendu sur cache exact')
    after=inventory(cache);common.check(after==before,'artefacts/autotune réécrits')
    pairs=re.findall(r'RIFE[^\n]*?: (\d+) paires, (\d+) interpolées, (\d+) coupes de scène, (\d+) dessins tenus',text);common.check(pairs,'compteurs RIFE absents')
    count,interp,cuts,held=(sum(int(r[i]) for r in pairs) for i in range(4));common.check(count>0 and interp>0 and cuts>0,'lecture/coupe RIFE non attestée')
    with stats.open(newline='') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    fresh=[r for r in rows if r['fresh']=='1'];common.check(fresh and max(int(r['pts_us']) for r in fresh)>=int((rec['clip']['duration']-.5)*1e6),'EOF réel non attesté')
    visible=common.visible_stats(stats,rows);common.check(visible and visible['images_neuves']>0,'Wayland non confirmé')
    motor=re.search(r'profil GPU : '+re.escape(motor_label)+r' · (\d+) mesures, total [^,]+, médiane ([0-9.]+) ms, p95 ([0-9.]+) ms',text)
    common.check(motor,'profil moteur GPU absent')
    fin=re.search(r'fin : (\d+) images neuves, (\d+) présentations, (\d+) sautées, (\d+) manquées',text);common.check(fin,'compteurs fin absents')
    return {'case':case,'variant':variant,'phase':name,'completed':True,'cache_unchanged':True,'source_pairs':count,'interpolated':interp,'cuts':cuts,'held':held,
        'fresh':len(fresh),'confirmed_fresh':visible['images_neuves'],'confirmed_fresh_hz':visible['images_neuves_s'],'visible_p50_ms':visible['visible_p50_ms'],
        'visible_p95_ms':visible['visible_p95_ms'],'visible_p99_ms':visible['visible_p99_ms'],'dropped':int(fin[3]),'missing':int(fin[4]),'motor_gpu_samples':int(motor[1]),
        'motor_gpu_p50_ms':float(motor[2]),'motor_gpu_p95_ms':float(motor[3]),'eof_last_pts_us':max(int(r['pts_us']) for r in fresh)}


def stage_a1_cpu(rec,c):
    old=REPORT/'abba-425-1080-v1';folder=old/'a1';out=REPORT/'abba-425-1080-a1-validated-v2.json'
    original=json.loads((old/'summary.json').read_text());common.check(not original['completed'] and len(original['rows'])==1 and original['rows'][0]['reason']=='route whole stock inattendue','défaut précédent différent')
    common.check(set(p.name for p in old.iterdir() if p.is_dir())=={'a1'},'plusieurs phases historiques')
    before=json.loads((folder/'cache-before.json').read_text());common.check({n:r['sha256'] for n,r in before.items()}==c['variants']['stock']['cache_sha256'],'cache A1 avant différent')
    expected=rec['programs']['stock']['app'];command=json.loads((folder/'command.json').read_text());common.check(command['argv'][0]==expected and command['argv'][2]==rec['clip']['file'] and '--rife-image' in command['argv'],'commande A1 différente')
    data=parse_reader('425-1080','stock','a1',rec,c,folder,before)
    proof={'status':'validated-existing-a1-cpu-only','row':data,'files_sha256':{p.name:wide.sha(p) for p in folder.iterdir() if p.is_file()},
           'original_summary_sha256':wide.sha(old/'summary.json'),'prepare_sha256':wide.sha(b.REC),'cache_before':before,'gpu_accessed':False,
           'gap':'A1 ran before interruption; BBA future not contiguous, report descriptive result with this timing gap, no A1 reroll'}
    if out.exists():common.check(json.loads(out.read_text())==proof,'reçu A1 déjà différent')
    else:common.dump(out,proof)
    print(json.dumps(data,ensure_ascii=False));return proof


def phase(case,variant,name,rec,c,out):
    folder=out/name;folder.mkdir();common.graphics_preflight(folder);common.snapshot(folder/'gpu-before.csv')
    v=c['variants'][variant];program=rec['programs'][variant];env=common.player_environment(Path(v['folder']))
    for key in list(env):
        if key.startswith('KIRARI_AB_') or key in ('LD_PRELOAD','LD_AUDIT'):env.pop(key,None)
    if variant=='mixed':env['KIRARI_AB_RIFE_VK_GRID_WIDE_PRIVATE']='1'
    env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    settings=Path(v['settings'][name]['path']);stats=folder/'frames.tsv';log=folder/'reader.log';cache=Path(v['cache']);before=inventory(cache)
    common.check({n:r['sha256'] for n,r in before.items()}==v['cache_sha256'],'cache avant run différent')
    argv=[program['app'],'play',rec['clip']['file'],'--debug','--mute','--no-resume','--present=wayland','--window=1920x1080',
          '--work-height=0','--rife=2','--motion=rife','--rife-image',f'--rife-model={c["whole"]["file"]}','--no-upscale',
          '--no-scene-map','--no-span-reuse','--no-span-tiles','--sdr',f'--data-dir={settings}',f'--stats={stats}']
    common.dump(folder/'command.json',{'argv':argv,'variant':variant,'phase':'artifact-warm, real reader EOF','env':{k:env.get(k) for k in ('HOME','XDG_CACHE_HOME','VK_ICD_FILENAMES','KIRARI_AB_RIFE_VK_GRID_WIDE_PRIVATE')},'timeout_s':120})
    common.dump(folder/'cache-before.json',before);(folder/'play.toml').write_text((settings/'play.toml').read_text())
    result={'case':case,'variant':variant,'phase':name,'completed':False}
    try:
        common.player_run(argv,log,120,env)
        common.dump(folder/'cache-after.json',inventory(cache));result=parse_reader(case,variant,name,rec,c,folder,before)
    except Exception as e:result['reason']=str(e)
    finally:common.snapshot(folder/'gpu-after.csv');common.dump(folder/'result.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True);return result


def run(case,rec,c,quality,out,resume=False):
    # Whole ABBA group is sequential under the two locks; no interleaving another candidate's workload.
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(common.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as z:
        for lock in (a,z):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();common.dump(out/'identity.json',{'prepare_sha256':wide.sha(b.REC),'case':case,'quality':quality,'schedule':SCHEDULE,'source':rec['clip'],'cold_scope':'existing cold artifacts preserved; measured reader stages are warm cache only'})
        previous=stage_a1_cpu(rec,c) if resume else None;rows=[previous['row']] if previous else []
        for v,n in SCHEDULE[1:] if resume else SCHEDULE:
            r=phase(case,v,n,rec,c,out);rows.append(r)
            if not r['completed']:
                common.dump(out/'summary.json',{'completed':False,'rows':rows,'reason':'first functional/identity failure, no reroll'});return 3
        fields=('fresh','confirmed_fresh','confirmed_fresh_hz','visible_p50_ms','visible_p95_ms','visible_p99_ms','dropped','missing','motor_gpu_p50_ms','motor_gpu_p95_ms')
        med={v:{f:statistics.median(r[f] for r in rows if r['variant']==v) for f in fields} for v in ('stock','mixed')}
        summary={'completed':True,'scope':'ABBA short native 1080p image-only strict with independent quality floor; desk load logged, no generalization','rows':rows,'median_across_two_runs':med}
        if resume:summary['interrupted_schedule']=previous['gap'];summary['a1_cpu_validation_sha256']=wide.sha(REPORT/'abba-425-1080-a1-validated-v2.json')
        common.dump(out/'summary.json',summary);print(json.dumps(summary['median_across_two_runs'],ensure_ascii=False));return 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=('425-1080','422lite-1080'),required=True);p.add_argument('--local-authorized',action='store_true');p.add_argument('--resume-bba',action='store_true');a=p.parse_args()
    common.check(not a.resume_bba or a.case=='425-1080','BBA historique uniquement 425')
    rec,c,quality,out=preflight(a.case,a.resume_bba)
    if not a.local_authorized:
        if a.resume_bba:stage_a1_cpu(rec,c)
        print('CPU PASS exact ABI/cache/quality/source; ABBA eligible',a.case)
    else:sys.exit(run(a.case,rec,c,quality,out,a.resume_bba))
