#!/usr/bin/env python3
"""One actual offline 4K FFV1 export each, strict 47 identical PTS/frame contract and GPU stage counters."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib

import prepare as p
import extend_nvidia as nv
import restore_assets as assets
import prepare_pool_profiles as pools
sys.path.insert(0,str(p.REPORT/'rife-fused-diagnostic'));import mixed_reader_qualify as common

OUT = p.HERE / 'gpu-v1'
SCHEDULE = ('stock', 'dual_conf', 'nvidia', *pools.NAMES)
ESTIMATE = 110 * 1024**2
SESSION_CAP = 810 * 1024**2
DISK_RESERVE = 1536 * 1024**2


def exclusive():
    line=subprocess.check_output(['btrfs','filesystem','du','--raw','-s',str(p.DEST)],text=True,timeout=30).splitlines()[-1];return int(line.split()[1])


def inv(variant,cache):return nv.inv(cache) if variant=='nvidia' else p.inventory(cache)


def cache_evidence(variant, before, after):
    common.check(before.keys() == after.keys(), 'Fichiers du cache ajoutés ou retirés '+variant)
    touched = []
    for name, old in before.items():
        new = after[name]
        if old == new:
            continue
        # prepare/cache.cpp touches the digest sidecar to record a successful cache hit.
        same_content = old | {'mtime_ns': new.get('mtime_ns')} == new
        common.check(variant == 'nvidia' and name.endswith('.engine.sha256')
                     and name.removesuffix('.sha256') in before and same_content
                     and new['mtime_ns'] >= old['mtime_ns'], 'Contenu ou fichier du cache différent '+name)
        touched.append(name)
    return {'contents_unchanged': True, 'digest_sidecars_touched': sorted(touched)}


def disk_room():
    return exclusive() + ESTIMATE <= SESSION_CAP and shutil.disk_usage(p.DEST).free >= DISK_RESERVE + ESTIMATE


def preflight(*, export=True, selection=None, check_play=True):
    r=json.loads(p.REC.read_text());n=json.loads(nv.REC.read_text());assert n['source_prepare_sha256']==p.sha(p.REC);r['variants']['nvidia']=n
    st=Path(r['source']['path']).stat();common.check((st.st_size,st.st_ino,st.st_mtime_ns)==(r['source']['bytes'],r['source']['inode'],r['source']['mtime_ns']),'source changed');common.check(p.sha(p.HIST)==r['historical_sha256'],'prior changed')
    common.check(p.sha(r['source']['path']) == r['source']['sha256'], 'source SHA changed')
    restored = assets.read(assets.RECEIPT)
    common.check(restored['prepare_sha256'] == p.sha(p.REC) and restored['nvidia_prepare_sha256'] == p.sha(nv.REC), 'restoration receipt changed')
    experiments = assets.read(pools.RECEIPT)
    key_audit = assets.read(pools.BUILD.parent / 'key-audit.json')
    common.check(experiments['build_sha256'] == p.sha(pools.BUILD) and experiments['parent_sha256'] == p.sha(p.REC)
                 and experiments['assets_sha256'] == p.sha(assets.RECEIPT), 'experimental receipt changed')
    common.check(tuple(experiments['variants']) == pools.NAMES, 'missing pool variants')
    for name in pools.NAMES:
        compiled = key_audit['variants'][name]
        common.check(compiled['exact_other_shader_blobs'] == 103 and compiled['spirv_val_vulkan1_2']
                     and len(compiled['rife_glue_occurrences']) == 6, 'shader audit '+name)
    r['variants'].update(experiments['variants'])
    anchor = Path(restored['assets'])
    common.check(assets.hashes(anchor) == restored['files'] and assets.hashes(anchor / 'models') == restored['models'], 'restored RC11 assets changed')
    for key, subdir in (('span', 'onnx'), ('rife', 'rife')):
        r[key]['path'] = str(anchor / 'models' / subdir / Path(r[key]['path']).name)
    r['public_lib'] = str(anchor / 'lib')
    for z in (r['span'],r['rife']):common.check(p.sha(z['path'])==z['sha256'],'weights changed')
    for v,z in r['variants'].items():
        if selection is not None and v not in selection:
            continue
        settings = Path(z['settings']) / 'settings.toml'
        pref = restored['preferences'].get(v)
        if pref is None:
            pref = {'path': str(settings), 'sha256': z['engine_settings_sha256'], 'backend': 'vulkan'}
        common.check(str(settings) == pref['path'] and p.sha(settings) == pref['sha256'], 'engine settings changed '+v)
        with settings.open('rb') as f:
            engines = tomllib.load(f)['engines']['preferred']
        common.check(engines == {'upscale': pref['backend'], 'interpolate': pref['backend']}, 'engine selection '+v)
        common.check(p.sha(z['app'])==z['app_sha256'] and p.sha(z['module'])==z['module_sha256'],'app/module '+v)
        cache_evidence(v, z['cache_initial'], inv(v, Path(z['cache'])))
        common.check(all(p.sha(Path(z['models'])/f)==h for f,h in z['derived_sha256'].items()),'models '+v)
        if check_play:
            common.check(p.sha(Path(z['settings'])/'play.toml')==z['settings_sha256'],'play settings '+v)
    common.check(inv('nvidia',Path(n['original_cache']))==n['original_cache_initial'],'NVIDIA original cache changed')
    if export:
        common.check(disk_room(), 'space exclusive not enough for first output')
    return r


def verify_video(path,folder,ref):
    stat=path.stat();digest=p.sha(path);command=['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,pix_fmt,time_base:frame=best_effort_timestamp','-show_frames','-of','json',str(path)]
    raw=subprocess.check_output(command,text=True,timeout=60);(folder/'ffprobe.json').write_text(raw);z=json.loads(raw);fmt=z['streams'][0];pts=[int(a['best_effort_timestamp']) for a in z['frames']];common.check(len(pts)==ref['frames'] and pts==ref['pts'] and all(fmt[k]==ref['format'][k] for k in ('codec_name','width','height','pix_fmt','time_base')),'export PTS/format/frame guard')
    md=folder/'framemd5.txt';subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(path),'-map','0:v:0','-f','framemd5',str(md)],check=True,timeout=90);common.check(len([x for x in md.read_text().splitlines() if x and not x.startswith('#')])==ref['frames'],'framemd5 count')
    return {'path':str(path),'sha256':digest,'bytes':stat.st_size,'frames':len(pts),'format':fmt,'pts':pts,'framemd5_sha256':p.sha(md),'ffprobe_sha256':p.sha(folder/'ffprobe.json'),'mechanical_video_guard':True}


def command(r,v,z,folder,output):
    if v=='nvidia':args=z['argv_template'];envpath=z['library_path'];opts={'KIRARI_AB_RIFE_D1_CRD':'0'}
    else:
        args=['play',r['source']['path'],'--debug','--mute','--no-resume','--window=1280x720','--present=open','--seconds=1','--sdr','--work-height=1080','--model='+r['span']['path'],'--rife=2','--motion=rife','--rife-model='+r['rife']['path'],'--no-span-native','--no-scene-map','--rife-image'];envpath=r['public_lib'];opts={'KIRARI_AB_TFIX_VK_PRIVATE':'1'}
        if v == 'dual_conf' or v in pools.NAMES:
            opts['KIRARI_AB_RIFE_VK_GRID_DUAL_PRIVATE'] = '1'
    env=common.player_environment(Path(z['profile']));env={k:x for k,x in env.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT','LD_LIBRARY_PATH')};env.update(opts,LD_LIBRARY_PATH=envpath,SDL_VIDEODRIVER='wayland',VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    argv=[z['app'],*args,f"--data-dir={z['settings']}",f'--stats={folder/"reader.tsv"}',f'--keys=0.5:export-lossless={output}'];return argv,env


def model_stages(stages, variant, *, temporalfix=True, span=True, rife=True):
    # NVIDIA's general upscale role includes TFix as well as SPAN. Select the
    # individual model intervals on both backends so this work is counted once.
    stems = {
        'tfix_encode': 'TemporalFix fusionné encodeur' if variant == 'nvidia' else 'TFix export encode',
        'tfix_window': 'TemporalFix fusionné fenêtre' if variant == 'nvidia' else 'TFix export fenêtre',
        'span': 'moteur SPAN FP16 natif' if variant == 'nvidia' else 'moteur 3×1080×1920',
        'rife': 'moteur 11×1088×1920' if variant == 'stock' else 'moteur RIFE fusionné',
    }
    selected = {}
    for role, stem in stems.items():
        if (not temporalfix and role.startswith('tfix_')) or (role == 'span' and not span) or (role == 'rife' and not rife):
            continue
        candidates = [s for name, s in stages.items() if name == stem or name.startswith(stem + ' ')]
        common.check(len(candidates) == 1, 'GPU stage missing or ambiguous '+role)
        selected[role] = candidates[0]
    return selected


def parse_export(text,v):
    start=[m.start() for m in re.finditer(r'export : source-cut\.mkv → ',text)];end=list(re.finditer(r'export terminé : (\d+) images, (\d+) octets, ([0-9.]+) s',text));common.check(len(start)==len(end)==1 and end[0].start()>start[0],'export unique terminé absent');block=text[start[0]:end[0].end()];before=text[:start[0]]
    common.check('3840x2160 à 47.952 i/s' in block and 'FFV1' in block and int(end[0][1])==47,'export route / reported 47')
    common.check('SPAN ×2' in block and 'RIFE ×2' in block and 'stabilisation temporelle light fusionnée' in before,'full chain not actually selected')
    for marker in ('TemporalFix Vulkan privé refusé','lecture sans elle','SPAN refusé après la préparation','RIFE à la place','repli Vulkan','construit en ','artefact réécrit','export arrêté','TFIX_VK_PRIVATE_INJECTION'):
        common.check(marker not in before+block,'refusal/fallback/rebuild '+marker)
    if v=='stock':common.check('vulkan' in block and 'rife_v4.25 fused' not in block and 'RIFE_VK_MIXED_DUAL_PRIVATE_V1' not in before,'stock Vulkan whole route mismatch')
    elif v == 'dual_conf' or v in pools.NAMES:
        common.check('vulkan' in block and 'rife_v4.25 fused' in block and 'sortie image [RIFE_VK_MIXED_DUAL_PRIVATE_V1]' in before,'dual image route mismatch')
        if v == 'sycl':
            common.check('banc pool SYCL : shaderInt64 actif sur le VkDevice adopté' in before, 'active SYCL device feature missing')
    else:common.check('tensorrt' in block and 'native' in block and 'rife_v4.25 fused' in block and 'TensorRT 110500 sur NVIDIA GeForce RTX 4070 Ti' in before,'NVIDIA native route mismatch')
    tfix=re.findall(r'stabilisation temporelle : (\d+) passes, (\d+) reflétées à un bord, (\d+) ingestions brutes encodées une fois',block);rife=re.findall(r'RIFE ×2 : (\d+) paires, (\d+) interpolées, (\d+) coupes de scène, (\d+) dessins tenus',block)
    common.check(len(tfix)==len(rife)==1 and int(tfix[0][0])>0 and int(rife[0][1])>0,'actual export TFix/RIFE counts absent');tfix=list(map(int,tfix[0]));rife=list(map(int,rife[0]))
    stages={}
    for name,n,total,p50,p95 in re.findall(r'EXPORT_GPU_STAGE (.*?) \| (\d+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+)',block):
        common.check(name not in stages,'duplicate stage');stages[name]={'samples':int(n),'total_ms':float(total),'p50_ms':float(p50),'p95_ms':float(p95)}
    model=model_stages(stages,v);counts={k:z['samples'] for k,z in model.items()};common.check(counts['tfix_encode']==tfix[2] and counts['tfix_window']==tfix[0] and counts['rife']==rife[1] and counts['span']>0,'GPU samples not equal actual role counters')
    return {'completed_export':True,'export_seconds':float(end[0][3]),'written_frames':int(end[0][1]),'written_bytes':int(end[0][2]),'route':block.splitlines()[0],'tfix_counts':tfix,'rife_counts':rife,'model_gpu_stages':model,'gpu_model_service_sum_ms':sum(x['total_ms'] for x in model.values()),'all_stage_times':stages,'model_counts':counts,'gpu_total_scope':'sum of four non-duplicate model-role GPU timestamp intervals; not whole-device union, lanes/codec/render may overlap; wall export separate'}


def cell(r,v):
    z=r['variants'][v];folder=OUT/v;folder.mkdir();output=p.DEST/v/'rendered.mkv';common.check(not output.exists() and disk_room(),'exclusive cap/free space before render')
    argv,env=command(r,v,z,folder,output);common.dump(folder/'command.json',{'argv':argv,'timeout_s':180,'env':{k:x for k,x in env.items() if k.startswith('KIRARI_AB_') or k in ('LD_LIBRARY_PATH','XDG_CACHE_HOME','VK_ICD_FILENAMES')}})
    common.graphics_preflight(folder);common.snapshot(folder/'gpu-before.csv');result={'variant':v,'completed':False};log=folder/'run.log'
    try:
        common.player_run(argv,log,180,env);result.update(parse_export(log.read_text(errors='strict'),v));result['video']=verify_video(output,folder,r['reference']);common.check(output.stat().st_size==result['written_bytes'],'written bytes mismatch')
        after=inv(v,Path(z['cache']));common.dump(folder/'cache-after.json',after);result['cache_evidence']=cache_evidence(v,z['cache_initial'],after);common.check(all(p.sha(Path(z['models'])/f)==h for f,h in z['derived_sha256'].items()),'derived models altered')
        common.check(exclusive() <= SESSION_CAP and shutil.disk_usage(p.DEST).free >= DISK_RESERVE,'scratch cap exceeded');result['cache_unchanged']=True;result['exclusive_bytes']=exclusive();result['completed']=True
    except Exception as e:result['reason']=str(e)
    finally:common.snapshot(folder/'gpu-after.csv');common.dump(folder/'result.json',result)
    print(json.dumps({k:result.get(k) for k in ('variant','completed','reason','written_frames','export_seconds','model_counts','gpu_model_service_sum_ms')}),flush=True);return result


def psnr(a,b,name):
    pa=Path(a['video']['path']);pb=Path(b['video']['path']);assert p.sha(pa)==a['video']['sha256'] and p.sha(pb)==b['video']['sha256'];stats=OUT/(name+'.psnr.txt');log=OUT/(name+'.psnr.log');cmd=['ffmpeg','-nostdin','-v','info','-i',str(pa),'-i',str(pb),'-lavfi','psnr=stats_file='+str(stats),'-an','-f','null','-'];
    with log.open('wb') as out:subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=90)
    vals=[float(x) for x in re.findall(r'psnr_avg:([\d.]+|inf)',stats.read_text())];common.check(len(vals)==47,'relative PSNR count');return {'scope':'descriptive relative output PSNR only, not independent full-chain oracle','min_db':min(vals),'finite_frames':sum(x!=float('inf') for x in vals),'stats_sha256':p.sha(stats),'log_sha256':p.sha(log)}


def compare_to_dual(results):
    comparisons = {}
    parent = results.get('dual_conf', {})
    if not parent.get('completed'):
        return comparisons
    for variant, row in results.items():
        if variant == 'dual_conf' or not row.get('completed'):
            continue
        same_frames = row['video']['framemd5_sha256'] == parent['video']['framemd5_sha256']
        same_counts = row['model_counts'] == parent['model_counts']
        comparison = {'same_decoded_frames': same_frames, 'same_model_counts': same_counts}
        if not same_frames:
            comparison['relative_psnr'] = psnr(parent, row, 'dual-' + variant)
        if same_counts:
            comparison['model_gpu_sum_delta_ms'] = row['gpu_model_service_sum_ms'] - parent['gpu_model_service_sum_ms']
        comparisons[variant] = comparison
    return comparisons


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--local-authorized',action='store_true');a=parser.parse_args();r=preflight()
    if not a.local_authorized:
        print('CPU offline compare preflight PASS', len(SCHEDULE), 'variants', exclusive(), 'exclusive bytes')
        return 0
    common.check(not OUT.exists(), 'Export déjà tenté')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as lock1,(p.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as lock2:
        for lock in (lock1,lock2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        OUT.mkdir()
        common.dump(OUT / 'identity.json', {
            'prepare_sha256': p.sha(p.REC), 'nvidia_prepare_sha256': p.sha(nv.REC),
            'pool_profiles_sha256': p.sha(pools.RECEIPT), 'schedule': SCHEDULE,
        })
        results = {}
        for variant in SCHEDULE:
            if not disk_room():
                results[variant] = {'completed': False, 'reason': 'Espace réservé au lecteur atteint'}
                break
            row = cell(r, variant)
            results[variant] = row
        good = len(results) == len(SCHEDULE) and all(row['completed'] for row in results.values())
        summary = {
            'completed': good, 'rows': results, 'comparisons_to_dual': compare_to_dual(results),
            'scope': r['scope'], 'exclusive_bytes': exclusive(),
            'experimental_change': 'same dual and conf chain, only TFix pool shader changes; SYCL also requests Int64',
        }
        common.dump(OUT / 'summary.json', summary)
        return 0 if good else 3


if __name__=='__main__':sys.exit(main())
