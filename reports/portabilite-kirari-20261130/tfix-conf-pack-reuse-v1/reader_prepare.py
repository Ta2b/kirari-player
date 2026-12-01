#!/usr/bin/env python3
"""CPU-only real reader ABBA contract; same public private4 app and stock SPAN/RIFE plans."""
import json
import os
from pathlib import Path
import shutil

import prepare as p

HERE=p.HERE/'reader-qualification';ROOT=p.UP/'tfix-conf-reader-v1';REC=HERE/'prepare-v1.json';CAP=128*1024**2
OLD=p.PUB/'gpu-reader-v1';SCHEDULE=(('base','a1'),('candidate','b1'),('candidate','b2'),('base','a2'))


def inventory(cache):return {x.name:{'sha256':p.sha(x),'bytes':x.stat().st_size,'inode':x.stat().st_ino,'mtime_ns':x.stat().st_mtime_ns} for x in sorted([*cache.glob('*.ajpvk'),cache/'autotune.tsv'])}


def main():
    assert not REC.exists() and not ROOT.exists() and shutil.disk_usage(p.UP).free>CAP+128*1024**2
    b=json.loads(p.REC.read_text());prior=json.loads((p.PUB/'preflight-reader.json').read_text());q=json.loads((p.HERE/'abba/summary.json').read_text());assert q['completed']
    for label in ('quality013','quality002'):assert json.loads((p.HERE/label/'result.json').read_text())['completed']
    template=json.loads((OLD/'on-s1-warm.command.json').read_text());old=template['argv'];program=Path(prior['reader']);assets=program.parent;assert str(program)==old[0] and p.sha(program)==prior['reader_sha256'] and p.sha(assets/'kirari_backend_vulkan.so')==prior['module_sha256']
    oldprofile=Path(next(x.split('=',1)[1] for x in old if x.startswith('--data-dir='))).parent;oldcache_root=oldprofile/'profil/.cache/kirari';oldcache=oldcache_root/'engines/vulkan';plans=template['plans_before']
    assert len(plans)==7 and all(p.sha(oldcache_root/'engines'/n)==v['sha256'] for n,v in plans.items())
    for n,v in b['cached_graphs'].items():assert plans[n]['sha256']==v['sha256']
    source=Path(old[2]);ss=source.stat();assert p.sha(source)==prior['source_sha256'];source_id={'path':str(source),'sha256':prior['source_sha256'],'bytes':ss.st_size,'inode':ss.st_ino,'mtime_ns':ss.st_mtime_ns}
    models={flag:{'path':str(assets/row['relative']),'sha256':row['sha256']} for flag,row in prior['models'].items()};assert all(p.sha(x['path'])==x['sha256'] for x in models.values())
    tfix=assets/'models/temporalfix/temporalfix_s1_v1.1_op18_fp16.onnx';assert p.sha(tfix)==prior['tfix_source_sha256']
    HERE.mkdir();ROOT.mkdir();stage=ROOT/'stage-candidate';stage.mkdir();shutil.copy2(program,stage/'kirari');shutil.copy2(b['module']['path'],stage/'kirari_backend_vulkan.so');assert p.sha(stage/'kirari')==prior['reader_sha256'] and p.sha(stage/'kirari_backend_vulkan.so')==b['module']['sha256']
    for name in ('models','luts','lib','fonts','engines.lock','kirari.png'):
        src=assets/name;assert src.exists();(stage/name).symlink_to(src.resolve(),target_is_directory=src.is_dir())
    programs={'base':{'app':str(program),'module':str(assets/'kirari_backend_vulkan.so'),'app_sha256':prior['reader_sha256'],'module_sha256':prior['module_sha256']},
              'candidate':{'app':str(stage/'kirari'),'module':str(stage/'kirari_backend_vulkan.so'),'app_sha256':p.sha(stage/'kirari'),'module_sha256':p.sha(stage/'kirari_backend_vulkan.so')}}
    profiles={};template_settings=(OLD/'on-s1-warm.play.toml').read_text();derived_hash={x.name:p.sha(x) for x in (oldcache_root/'modeles').iterdir() if x.is_file()};assert len(derived_hash)==7
    for v in ('base','candidate'):
        folder=ROOT/v;cache_root=folder/'profil/.cache/kirari';cache=cache_root/'engines/vulkan';cache.mkdir(parents=True);derived=cache_root/'modeles';derived.mkdir()
        for n,i in plans.items():src=oldcache_root/'engines'/n;dst=cache_root/'engines'/n;shutil.copy2(src,dst);assert p.sha(dst)==i['sha256']
        for x in (oldcache/'autotune.tsv',*oldcache.glob('pipelines-*.bin')):shutil.copy2(x,cache/x.name);assert p.sha(cache/x.name)==p.sha(x)
        for n,h in derived_hash.items():shutil.copy2(oldcache_root/'modeles'/n,derived/n);assert p.sha(derived/n)==h
        settings={}
        for v2,n in SCHEDULE:
            if v2!=v:continue
            cfg=folder/('settings-'+n);cfg.mkdir();line=next(x for x in template_settings.splitlines() if x.startswith('install_dir = '));text=p.replace(template_settings,line,f'install_dir = "{cfg/"moteurs"}"');(cfg/'play.toml').write_text(text);settings[n]={'path':str(cfg),'sha256':p.sha(cfg/'play.toml')}
        profiles[v]={'folder':str(folder),'cache':str(cache),'cache_initial':inventory(cache),'models':str(derived),'settings':settings}
    argv_template=[x for x in old[1:] if not x.startswith('--data-dir=') and not x.startswith('--stats=')]
    result={'scope':'real warm reader ABBA same original full video PTS220–226s, 1080p→2160 stock SPAN and RIFE whole, TFix light ON both; only conf module delta. Original functional guards preserved, cadence descriptive','gpu_accessed':False,'prepare_sha256':p.sha(p.REC),'isolated_abba_sha256':p.sha(p.HERE/'abba/summary.json'),'source':source_id,'model_paths':models,'tfix_source':{'path':str(tfix),'sha256':p.sha(tfix)},'programs':programs,'profiles':profiles,'derived_sha256':derived_hash,'public_lib_dir':prior['public_lib_dir'],'argv_template':argv_template,'guards':prior['guards'],'old_reader_result_sha256':p.sha(OLD/'on-s1-warm.result.json'),'schedule':SCHEDULE,'cap_bytes':CAP}
    result['scratch_initial_bytes']=sum(x.stat().st_size for x in ROOT.rglob('*') if x.is_file() and not x.is_symlink());assert result['scratch_initial_bytes']<CAP-16*1024**2
    REC.write_text(json.dumps(result,indent=2)+'\n');print('CPU TFix conf reader ABBA ready',result['scratch_initial_bytes'])


if __name__=='__main__':main()
