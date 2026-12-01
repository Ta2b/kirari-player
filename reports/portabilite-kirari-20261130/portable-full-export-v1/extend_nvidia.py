#!/usr/bin/env python3
"""CPU-only third offline export cell with identity-exact TensorRT 11.5 module and native warm plans."""
import json
from pathlib import Path
import re
import subprocess

import prepare as p

REC=p.HERE/'nvidia-prepare.json';STAGE=p.UP/'cert-exact-stage/stage';ORIGINAL=p.UP/'combined-11.5';OLD=p.UP/'export-combined-11.5';DEST=p.DEST/'nvidia'


def inv(cache):
    # Lock files can be opened even in cache-only; stable payloads are plans, sidecars and timed verdicts.
    return {f.name:{'sha256':p.sha(f),'bytes':f.stat().st_size,'inode':f.stat().st_ino,'mtime_ns':f.stat().st_mtime_ns} for f in sorted(cache.iterdir()) if f.is_file() and not f.name.endswith(('.build-lock','.key-lock','.lock'))}


def main():
    assert not REC.exists() and not DEST.exists();common=json.loads(p.REC.read_text());proof=json.loads((STAGE.parent/'stage-proof.json').read_text());warm=json.loads((ORIGINAL/'warm.result.json').read_text());old=json.loads((OLD/'command.json').read_text())
    assert old['source_sha256']==common['source']['sha256'] and old['cache_before']==warm['cache_after'];expected=warm['cache_after']
    module=STAGE/'kirari_backend_tensorrt.so';assert p.sha(module)==proof['binaries'][module.name]['sha256']=='bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4'
    oldcache=ORIGINAL/'profil/.cache/kirari/engines';oldmodels=oldcache.parent/'modeles';initial=inv(oldcache);assert {k:v['sha256'] for k,v in initial.items() if k.endswith('.engine')}==expected
    stage=DEST/'bin';stage.mkdir(parents=True);app=stage/'kirari';p.copy_reflink(p.DEST/'kirari',app);assert p.sha(app)==common['variants']['stock']['app_sha256']
    stage_symlinks={}
    for name in ('kirari_backend_tensorrt.so','kirari_backend_vulkan.so','models','luts','libnvinfer.so.11','libnvinfer_builder_resource_ptx.so.11.5.0','libnvinfer_builder_resource_sm89.so.11.5.0','libnvinfer_plugin.so.11','libnvonnxparser.so.11','libnvrtc-builtins.so.13.5','libnvrtc.so.13','trtexec'):
        src=STAGE/name;assert src.exists();(stage/name).symlink_to(src.resolve(),target_is_directory=src.is_dir());stage_symlinks[name]=str(src.resolve())
    root=DEST/'profil/.cache/kirari';cache=root/'engines';cache.mkdir(parents=True);models=root/'modeles';models.mkdir()
    for f in oldcache.iterdir():
        if f.is_file():p.copy_reflink(f,cache/f.name)
    derived={}
    for f in oldmodels.iterdir():
        if f.is_file():p.copy_reflink(f,models/f.name);derived[f.name]=p.sha(f)
    assert inv(oldcache)==initial and {k:v['sha256'] for k,v in inv(cache).items() if k.endswith('.engine')}==expected
    settings=DEST/'settings';settings.mkdir();text=(OLD/'settings/play.toml').read_text();assert "temporal_fix = 'light'" in text and 'upscale = true' in text and 'fast_precision = false' in text and "rife_fused = true" in text
    # Exact output warp contract differs from stock NVIDIA historical comparison (cubic): force comparison bilinear as Vulkan dual requires.
    text=p.r(text,'cubic_warp = true','cubic_warp = false');inst=next(line for line in text.splitlines() if line.startswith('install_dir = '));text=p.r(text,inst,f"install_dir = '{settings/'moteurs'}'");(settings/'play.toml').write_text(text)
    argv=[x for x in old['argv'][1:] if not any(x.startswith(k) for k in ('--data-dir=','--stats=','--bench-out=','--keys='))];assert '--span-native' in argv and '--trt-cache-only' in argv and '--rife=2' in argv and '--rife-image' not in argv
    record={'scope':'same source, exact warm TensorRT 11.5 native SPAN/motion recipe and same instrumented app TU; bilinear instead of historical cubic to match Vulkan output warp; actual motion consumer differs from Vulkan image mode, report workload counts; no GPU accessed','source_prepare_sha256':p.sha(p.REC),'stage_receipt_sha256':p.sha(STAGE.parent/'stage-proof.json'),'prior_warm_sha256':p.sha(ORIGINAL/'warm.result.json'),'prior_export_sha256':p.sha(OLD/'command.json'),'app':str(app),'app_sha256':p.sha(app),'module':str(stage/module.name),'module_sha256':p.sha(module),'stage_symlinks':stage_symlinks,'profile':str(DEST),'cache':str(cache),'cache_initial':inv(cache),'original_cache':str(oldcache),'original_cache_initial':initial,'models':str(models),'derived_sha256':derived,'settings':str(settings),'settings_sha256':p.sha(settings/'play.toml'),'argv_template':argv,'library_path':str(STAGE),'warp':'bilinear explicit (previous export cubic; same motion plans, different consumer math)','plans_expected':expected};REC.write_text(json.dumps(record,indent=2)+'\n');print('CPU NVIDIA offline export preflight ready',len(expected),'plans')


if __name__=='__main__':main()
